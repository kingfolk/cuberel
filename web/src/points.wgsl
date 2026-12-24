// One square for each row. The columns are the buffers that a query wrote.
struct Settings {
    low: vec2f,
    // 1 / (largest - smallest value)
    scale: vec2f,
    // Half the size of a square, where the canvas is 2 wide and 2 high.
    radius: vec2f,
    alpha: f32,
    x_float: u32,
    y_float: u32,
    x_nullable: u32,
    y_nullable: u32,
}
@group(0) @binding(0) var<uniform> settings: Settings;
@group(0) @binding(1) var<storage, read> x: array<u32>;
@group(0) @binding(2) var<storage, read> y: array<u32>;
@group(0) @binding(3) var<storage, read> x_valid: array<u32>;
@group(0) @binding(4) var<storage, read> y_valid: array<u32>;

fn number(word: u32, float: u32) -> f32 {
    return select(f32(bitcast<i32>(word)), bitcast<f32>(word), float != 0);
}

@vertex
fn corner(@builtin(vertex_index) corner: u32, @builtin(instance_index) row: u32) -> @builtin(position) vec4f {
    let is_null = (settings.x_nullable != 0 && x_valid[row] == 0)
        || (settings.y_nullable != 0 && y_valid[row] == 0);
    if is_null {
        // Outside of the canvas.
        return vec4f(2, 2, 2, 1);
    }
    let value = vec2f(number(x[row], settings.x_float), number(y[row], settings.y_float));
    // A margin, so that no point is cut in half.
    let center = ((value - settings.low) * settings.scale * 2 - 1) * (1 - settings.radius);
    let offset = vec2f(f32(corner & 1), f32(corner >> 1)) * 2 - 1;
    return vec4f(center + offset * settings.radius, 0, 1);
}

@fragment
fn color() -> @location(0) vec4f {
    return vec4f(0.12, 0.33, 0.72, settings.alpha);
}
