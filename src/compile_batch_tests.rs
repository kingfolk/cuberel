//! A filtered pipeline's first launch compiles every kernel the submission
//! needs in one batch. The queued set is exact and per executor; no queued
//! kernel is one the submission never launches; results are unchanged. The
//! fused integer path keeps compiling each kernel at its own launch.
use super::{FusionMode, Pipeline};
use crate::{
    Aggregate, AggregateReductionMode, AggregateValue, Batch, ColumnData, DataType, Executor,
    Parameters, Schema, col, param, prepare, resident::HostColumn,
};
use cubecl::Device;

fn values(column: &HostColumn) -> Vec<Option<i32>> {
    match column {
        HostColumn::I32(column) => column.iter().collect(),
        _ => panic!("expected an I32 projection"),
    }
}

fn filtered_projection(device: Device) {
    let e = Executor::new(device.client()).unwrap();
    // Names and shapes used nowhere else, so the expression kernels are new to
    // this process and each must be defined exactly once.
    let schema = Schema::new(
        &[("fq_a", DataType::I32), ("fq_b", DataType::I32)],
        &[("fq_k", DataType::I32)],
    )
    .unwrap();
    let rows = 257;
    let a: Vec<i32> = (0..rows).collect();
    let b: Vec<i32> = (0..rows).map(|i| 3 * i - 100).collect();
    let batch = e
        .upload(
            &Batch::new(rows as usize)
                .with_column("fq_a", ColumnData::I32(&a))
                .unwrap()
                .with_column("fq_b", ColumnData::I32(&b))
                .unwrap(),
        )
        .unwrap();
    let (fa, fb) = (|| col("fq_a"), || col("fq_b"));
    let projections = [
        fa() + fb(),
        fa() * fb(),
        fb() + fb() * fa(),
        fa() * fa() + fb(),
    ];
    let mut query = Pipeline::new()
        .filter(prepare(&fa().lt(param("fq_k")), &schema).unwrap())
        .fusion(FusionMode::Unfused);
    for (i, p) in projections.iter().enumerate() {
        query = query.project(format!("p{i}"), prepare(p, &schema).unwrap());
    }
    let parameters = Parameters::new().with("fq_k", 200_i32).unwrap();
    let expected: [Vec<Option<i32>>; 4] = [
        (0..200).map(|i| Some(a[i] + b[i])).collect(),
        (0..200).map(|i| Some(a[i] * b[i])).collect(),
        (0..200).map(|i| Some(b[i] + b[i] * a[i])).collect(),
        (0..200).map(|i| Some(a[i] * a[i] + b[i])).collect(),
    ];
    // 257 rows exceed one selection tile, so the scan has an offset level:
    // predicate + Scan + AddOffsets + Scatter + four selected projections.
    assert!(e.cube_size() < 257);
    let launched_kernels = 1 + 3 + 4;
    for run in 0..2 {
        let defined = e.define_count();
        let out = e
            .execute_pipeline(&query, &batch, &parameters)
            .unwrap()
            .materialize()
            .unwrap();
        assert_eq!(out.row_count, 200);
        for (column, expected) in out.projections.iter().zip(&expected) {
            assert_eq!(&values(column.data()), expected);
        }
        assert_eq!(e.queued_kernel_count(), launched_kernels, "run {run}");
        let defined = e.define_count() - defined;
        if run == 0 {
            // The five expression kernels are new; the selection stages may
            // already be cached by other tests. More would mean a queued kernel
            // the submission never launched.
            assert!(
                (5..=launched_kernels).contains(&defined),
                "defined {defined}"
            );
        } else {
            assert_eq!(defined, 0);
        }
    }
}

fn integer_aggregate(device: Device) {
    let e = Executor::new(device.client())
        .unwrap()
        .with_aggregate_reduction_mode(AggregateReductionMode::MultiRow);
    let schema = Schema::from_fields(
        &[crate::Field::new("fq_x", DataType::I32).with_nullable(true)],
        &[],
    )
    .unwrap();
    // Enough rows for a merge level after the first stage.
    let rows = 5000;
    let x: Vec<i32> = (0..rows).map(|i| (i * 7919) % 2001 - 1000).collect();
    let validity: Vec<u32> = (0..rows).map(|i| u32::from(i % 5 != 0)).collect();
    let batch = e
        .upload(
            &Batch::new(rows as usize)
                .with_column(
                    "fq_x",
                    ColumnData::NullableI32 {
                        values: &x,
                        validity: &validity,
                    },
                )
                .unwrap(),
        )
        .unwrap();
    let xp = prepare(&col("fq_x"), &schema).unwrap();
    let query = Pipeline::new()
        .filter(prepare(&col("fq_x").lt(col("fq_x") + col("fq_x")), &schema).unwrap())
        .aggregate("sum", Aggregate::Sum(xp.clone()))
        .aggregate("min", Aggregate::Min(xp.clone()))
        .aggregate("valid", Aggregate::Count(xp))
        .aggregate("rows", Aggregate::CountStar);
    // x < 2x holds exactly for valid positive x; NULL comparisons filter out.
    let kept: Vec<i64> = (0..rows as usize)
        .filter(|&i| validity[i] == 1 && x[i] > 0)
        .map(|i| i64::from(x[i]))
        .collect();
    for run in 0..2 {
        let defined = e.define_count();
        let pipeline = e
            .execute_pipeline(&query, &batch, &Parameters::new())
            .unwrap();
        assert!(pipeline.graph().is_fused());
        let out = pipeline.materialize().unwrap();
        let value = |name: &str| {
            out.aggregates
                .iter()
                .find(|a| a.name == name)
                .unwrap()
                .value
                .clone()
        };
        assert_eq!(value("sum"), AggregateValue::I64(Some(kept.iter().sum())));
        assert_eq!(
            value("min"),
            AggregateValue::I32(kept.iter().min().map(|&v| v as i32))
        );
        assert_eq!(value("valid"), AggregateValue::Count(kept.len() as u64));
        assert_eq!(value("rows"), AggregateValue::Count(kept.len() as u64));
        // Not queued: compiling the two kernels together saved little and
        // checking each submission's kernel identity slowed warm queries.
        assert_eq!(e.queued_kernel_count(), 0, "run {run}");
        let defined = e.define_count() - defined;
        assert_eq!(defined, if run == 0 { 2 } else { 0 }, "run {run}");
    }
}

#[cfg(feature = "cpu")]
#[test]
fn cpu_filtered_projection_compiles_its_kernels_together() {
    filtered_projection(Device::cpu().unwrap());
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_filtered_projection_compiles_its_kernels_together() {
    filtered_projection(Device::metal(Default::default()).unwrap());
}

#[cfg(feature = "cpu")]
#[test]
fn cpu_integer_aggregate_compiles_at_each_launch() {
    integer_aggregate(Device::cpu().unwrap());
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_integer_aggregate_compiles_at_each_launch() {
    integer_aggregate(Device::metal(Default::default()).unwrap());
}
