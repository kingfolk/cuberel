//! The table of `demo.html`: made-up taxi trips in a made-up city. They have the
//! patterns that real ones have, so that a filter on one chart changes the others.

use datafusion::arrow::{
    array::{ArrayRef, Int32Array, RecordBatch, StringArray},
    error::ArrowError,
};
use std::{f32::consts::TAU, sync::Arc};

/// The city in metres.
const SIZE: [f32; 2] = [40_000.0, 16_000.0];

struct Zone {
    name: &'static str,
    center: [f32; 2],
    /// Of the trips around the center, in metres.
    spread: f32,
    /// Between the streets and the axes.
    angle: f32,
    /// How many trips start in each hour of the day.
    hours: &'static [u32; 24],
    trips: u32,
}

const HOMES: [u32; 24] = [
    2, 1, 1, 1, 2, 6, 16, 30, 28, 14, 9, 8, 8, 8, 8, 8, 9, 11, 13, 14, 12, 9, 6, 3,
];
const OFFICES: [u32; 24] = [
    2, 1, 1, 1, 1, 1, 3, 7, 11, 11, 11, 14, 14, 12, 11, 12, 16, 27, 31, 24, 17, 14, 9, 4,
];
const NIGHTS: [u32; 24] = [
    26, 20, 13, 6, 2, 1, 1, 2, 3, 4, 5, 8, 9, 7, 6, 6, 8, 11, 15, 19, 24, 29, 33, 31,
];
const TRAVEL: [u32; 24] = [
    7, 4, 2, 2, 4, 10, 14, 14, 13, 13, 13, 13, 13, 13, 14, 14, 15, 15, 15, 14, 15, 16, 15, 11,
];

#[rustfmt::skip]
const ZONES: [Zone; 8] = [
    Zone { name: "金融城", center: [20_500.0, 6_000.0], spread: 1_500.0, angle: 0.0, hours: &OFFICES, trips: 24 },
    Zone { name: "老城", center: [17_000.0, 10_600.0], spread: 1_700.0, angle: 0.35, hours: &NIGHTS, trips: 19 },
    Zone { name: "科技园", center: [28_500.0, 4_600.0], spread: 1_600.0, angle: -0.25, hours: &OFFICES, trips: 15 },
    Zone { name: "西苑", center: [9_000.0, 11_400.0], spread: 2_000.0, angle: 0.15, hours: &HOMES, trips: 14 },
    Zone { name: "东湖", center: [30_000.0, 11_600.0], spread: 1_900.0, angle: 0.6, hours: &HOMES, trips: 12 },
    Zone { name: "大学城", center: [11_000.0, 4_200.0], spread: 1_400.0, angle: -0.5, hours: &NIGHTS, trips: 7 },
    Zone { name: "南站", center: [22_500.0, 2_000.0], spread: 700.0, angle: 0.1, hours: &TRAVEL, trips: 6 },
    Zone { name: "机场", center: [36_800.0, 8_300.0], spread: 600.0, angle: 0.8, hours: &TRAVEL, trips: 5 },
];

struct Random(u32);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 17;
        self.0 ^= self.0 << 5;
        self.0
    }
    /// At least 0 and less than 1.
    fn unit(&mut self) -> f32 {
        (self.next() >> 8) as f32 / (1 << 24) as f32
    }
    /// Close to a normal distribution, with a deviation of 1.
    fn normal(&mut self) -> f32 {
        (self.unit() + self.unit() + self.unit() + self.unit() - 2.0) * 1.732
    }
    /// An index, as often as its weight says.
    fn weighted(&mut self, weights: impl Iterator<Item = u32> + Clone) -> usize {
        let mut left = self.next() % weights.clone().sum::<u32>();
        let mut weights = weights;
        let passed = weights.position(|w| {
            let here = left < w;
            left = left.saturating_sub(w);
            here
        });
        passed.unwrap_or_default()
    }
}

fn river(x: f32) -> f32 {
    8_200.0 + 1_300.0 * (x / 5_200.0).sin() + 500.0 * (x / 2_100.0).cos()
}

/// Where a trip from `zone` starts: on a street, a main road or the ring road.
fn place(zone: &Zone, random: &mut Random) -> [f32; 2] {
    let kind = random.unit();
    if kind < 0.16 {
        let other = &ZONES[random.next() as usize % ZONES.len()];
        // Fewer the further away, and on either lane.
        let (t, side) = (random.unit().powi(2), random.normal() * 22.0);
        return [0, 1].map(|i| zone.center[i] + (other.center[i] - zone.center[i]) * t + side);
    }
    if kind < 0.20 {
        let (angle, side) = (random.unit() * TAU, 1.0 + random.normal() * 0.003);
        return [
            20_000.0 + 14_500.0 * side * angle.cos(),
            8_000.0 + 6_300.0 * side * angle.sin(),
        ];
    }
    let mut at = [0, 1].map(|_| random.normal() * zone.spread);
    // To the next street; every fourth is a large one.
    let axis = (random.next() & 1) as usize;
    let pitch = if random.unit() < 0.4 { 1_000.0 } else { 250.0 };
    at[axis] = (at[axis] / pitch).round() * pitch + random.normal() * 12.0;
    let (sin, cos) = zone.angle.sin_cos();
    let x = zone.center[0] + at[0] * cos - at[1] * sin;
    let y = zone.center[1] + at[0] * sin + at[1] * cos;
    // Nobody starts in the river.
    let (middle, half) = (river(x), 260.0);
    let y = match y - middle {
        d if d.abs() >= half => y,
        d => middle + (half + random.unit() * 60.0).copysign(d),
    };
    [x, y]
}

/// The same made-up rows every time, in batches of `batch_rows`.
pub fn trips(rows: usize, batch_rows: usize) -> Result<Vec<RecordBatch>, ArrowError> {
    let mut random = Random(0x2545_f491);
    let mut batches = Vec::new();
    for start in (0..rows.max(1)).step_by(batch_rows) {
        let count = batch_rows.min(rows - start);
        let mut columns: [Vec<i32>; 6] = std::array::from_fn(|_| Vec::with_capacity(count));
        let mut names = Vec::with_capacity(count);
        for _ in 0..count {
            let zone = &ZONES[random.weighted(ZONES.iter().map(|z| z.trips))];
            let hour = random.weighted(zone.hours.iter().copied());
            let week = loop {
                let week = random.next() % 52;
                let holiday = matches!(week, 5 | 6 | 39);
                let season = 0.72 + 0.2 * ((week as f32 - 14.0) / 52.0 * TAU).sin();
                if random.unit() < if holiday { 0.42 } else { season } {
                    break week;
                }
            };
            let at = place(zone, &mut random);
            let at = [0, 1].map(|i| at[i].clamp(0.0, SIZE[i] - 1.0));
            // Longer trips from the edge of the city, slower ones in the rush hour.
            let edge = (at[0] - 20_000.0).hypot(at[1] - 7_000.0) / 1_000.0;
            let chance = (1.0 - random.unit()) * (1.0 - random.unit());
            let kilometres = 0.8 - chance.ln() * (1.3 + edge * 0.24);
            let slow = if matches!(hour, 7..=9 | 17..=19) {
                3.4
            } else {
                2.2
            };
            let minutes = 2.0 + kilometres * slow * (0.8 + 0.4 * random.unit());
            let fare = 9.0 + kilometres * 2.1 + minutes * 0.3;
            let row = [
                at[0] as i32,
                at[1] as i32,
                hour as i32,
                week as i32,
                minutes.min(180.0) as i32,
                fare.min(99.0) as i32,
            ];
            for (column, value) in columns.iter_mut().zip(row) {
                column.push(value);
            }
            names.push(zone.name);
        }
        let zone: ArrayRef = Arc::new(StringArray::from_iter_values(names));
        let columns = columns.map(|c| Arc::new(Int32Array::from(c)) as ArrayRef);
        let columns = ["x", "y", "hour", "week", "minutes", "fare"]
            .into_iter()
            .zip(columns);
        batches.push(RecordBatch::try_from_iter(columns.chain([("zone", zone)]))?);
    }
    Ok(batches)
}
