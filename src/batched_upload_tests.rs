use super::Executor;
use crate::{
    Aggregate, AggregateReadbackMode, AggregateValue, Batch, ColumnData, DataType, ExecutionError,
    Field, FusionMode, InputUploadMode, Parameters, Pipeline, ResourceBudget, Schema, col, param,
    prepare,
};
use cubecl::Device;

fn raw(client: &cubecl::prelude::Client, handle: cubecl::server::Handle) -> Vec<u8> {
    client.read_one(handle).unwrap().to_vec()
}
fn native(words: &[u32]) -> Vec<u8> {
    words.iter().flat_map(|v| v.to_ne_bytes()).collect()
}

fn exercise(device: Device) {
    let separate = Executor::new(device.client()).unwrap();
    let e = separate
        .clone()
        .with_input_upload_mode(InputUploadMode::Batched)
        .with_aggregate_readback_mode(AggregateReadbackMode::Batched);
    assert_eq!(separate.input_upload_mode(), InputUploadMode::Separate);
    let mut x = [99, 10, 30, 40, 50, 60, 99];
    let mut xv = [9, 1, 1, 0, 1, 1, 8];
    let mut y = [99, -7, 100, 123, i32::MIN, i32::MAX, 99];
    let mut yv = [9, 1, 0, 1, 1, 1, 8];
    let bits = [
        0xdeadbeef, 0x7fc12345, 0x80000000, 0x7f800000, 0xff800000, 0xffc54321, 0xdeadbeef,
    ];
    let mut f: Vec<f32> = bits.iter().copied().map(f32::from_bits).collect();
    let mut fv = [9, 1, 0, 1, 1, 0, 8];
    let host = Batch::new(5)
        .with_column(
            "x",
            ColumnData::NullableI32 {
                values: &x[1..6],
                validity: &xv[1..6],
            },
        )
        .unwrap()
        .with_column(
            "y",
            ColumnData::NullableI32 {
                values: &y[1..6],
                validity: &yv[1..6],
            },
        )
        .unwrap()
        .with_column(
            "f",
            ColumnData::NullableF32 {
                values: &f[1..6],
                validity: &fv[1..6],
            },
        )
        .unwrap();
    let alignment = e.client.properties().memory.alignment;
    let backing = 6 * 20u64.div_ceil(alignment) * alignment;
    let rejected = e.clone().with_budget(ResourceBudget {
        max_device_bytes: backing - 1,
        ..ResourceBudget::UNLIMITED
    });
    let before = e.stats();
    let buffers_before = e.upload_buffers();
    assert!(matches!(
        rejected.upload(&host),
        Err(ExecutionError::Budget(_))
    ));
    assert_eq!(e.stats(), before);
    assert_eq!(e.upload_buffers(), buffers_before);
    let admitted = e.clone().with_budget(ResourceBudget {
        max_device_bytes: backing,
        ..ResourceBudget::UNLIMITED
    });
    let batch = admitted.upload(&host).unwrap();
    assert_eq!(batch.logical_bytes().unwrap(), backing);
    let stats = e.stats();
    assert_eq!(stats.upload_calls - before.upload_calls, 1);
    assert_eq!(e.upload_buffers() - buffers_before, 6);
    assert_eq!(stats.upload_bytes - before.upload_bytes, 120);
    assert_eq!(stats.allocation_calls - before.allocation_calls, 1);
    assert_eq!(stats.allocation_bytes - before.allocation_bytes, backing);
    let handles = batch.handles();
    let id = handles[0].memory.clone().binding().id().value;
    assert!(
        handles
            .iter()
            .all(|h| h.memory.clone().binding().id().value == id)
    );
    assert_eq!(
        batch
            .source
            .allocations([handles[0].clone()])
            .values()
            .sum::<u64>(),
        backing
    );
    drop(handles);
    drop(host);
    x.fill(0);
    xv.fill(0);
    y.fill(0);
    yv.fill(0);
    f.fill(0.);
    fv.fill(0);
    assert_eq!(
        raw(&e.client, batch.value_handle("x")),
        native(&[10, 30, 40, 50, 60])
    );
    assert_eq!(
        raw(&e.client, batch.validity_handle("x")),
        native(&[1, 1, 0, 1, 1])
    );
    assert_eq!(raw(&e.client, batch.value_handle("f")), native(&bits[1..6]));
    assert_eq!(
        raw(&e.client, batch.validity_handle("f")),
        native(&[1, 0, 1, 1, 0])
    );
    let schema = Schema::from_fields(
        &[
            Field::new("x", DataType::I32).with_nullable(true),
            Field::new("y", DataType::I32).with_nullable(true),
        ],
        &[Field::new("limit", DataType::I32)],
    )
    .unwrap();
    let parameters = Parameters::new().with("limit", 30i32).unwrap();
    let predicate = prepare(&col("x").ge(param("limit")), &schema).unwrap();
    let argument = prepare(&col("y"), &schema).unwrap();
    let query = Pipeline::new()
        .filter(predicate.clone())
        .aggregate("rows", Aggregate::CountStar)
        .aggregate("valid", Aggregate::Count(argument.clone()))
        .aggregate("sum", Aggregate::Sum(argument.clone()))
        .aggregate("min", Aggregate::Min(argument.clone()))
        .aggregate("max", Aggregate::Max(argument));
    let expected = [
        AggregateValue::Count(3),
        AggregateValue::Count(2),
        AggregateValue::I64(Some(-1)),
        AggregateValue::I32(Some(i32::MIN)),
        AggregateValue::I32(Some(i32::MAX)),
    ];
    for mode in [FusionMode::Required, FusionMode::Unfused] {
        let pending = separate
            .execute_pipeline(&query.clone().fusion(mode), &batch, &parameters)
            .unwrap();
        assert_eq!(pending.estimate().input_bytes, backing);
        assert!(pending.residency_bytes() >= backing);
        assert!(pending.residency_bytes() <= pending.estimate().retained_bytes);
        let clone = pending.clone();
        drop(pending);
        let output = std::thread::spawn(move || clone.materialize())
            .join()
            .unwrap()
            .unwrap();
        assert_eq!(output.row_count, 3);
        assert_eq!(
            output
                .aggregates
                .into_iter()
                .map(|x| x.value)
                .collect::<Vec<_>>(),
            expected
        );
    }
    // The host convenience selection uploads only referenced x planes; it must
    // still charge padded backing and preserve that metadata after host drop.
    let host = Batch::new(5)
        .with_column(
            "x",
            ColumnData::NullableI32 {
                values: &[10, 30, 40, 50, 60],
                validity: &[1, 1, 0, 1, 1],
            },
        )
        .unwrap();
    let host_backing = 2 * 20u64.div_ceil(alignment) * alignment;
    // Exact for five rows in one cube; smaller devices add a scan level.
    if e.cube_size() < 5 {
        return;
    }
    // Two 20-byte predicate planes, 20-byte ranks, 4-byte count, 20-byte indices.
    let host_selection_budget = host_backing + 84;
    let stats = e.stats();
    let rejected = e.clone().with_budget(ResourceBudget {
        max_device_bytes: host_selection_budget - 1,
        ..ResourceBudget::UNLIMITED
    });
    assert!(matches!(
        rejected.select(&predicate, &host, &parameters),
        Err(ExecutionError::Budget(_))
    ));
    assert_eq!(e.stats(), stats);
    let host_selection = e
        .clone()
        .with_budget(ResourceBudget {
            max_device_bytes: host_selection_budget,
            ..ResourceBudget::UNLIMITED
        })
        .select(&predicate, &host, &parameters)
        .unwrap();
    assert_eq!(host_selection.residency().dependency_bytes, host_backing);
    drop(host);
    assert_eq!(host_selection.materialize().unwrap(), [1, 3, 4]);
    let selected = e.select_resident(&predicate, &batch, &parameters).unwrap();
    assert_eq!(selected.residency().dependency_bytes, backing);
    drop(batch);
    assert_eq!(
        std::thread::spawn(move || selected.materialize())
            .join()
            .unwrap()
            .unwrap(),
        [1, 3, 4]
    );
    let before = e.stats();
    let planes = e.upload_buffers();
    e.upload(
        &Batch::new(0)
            .with_column("x", ColumnData::I32(&[]))
            .unwrap(),
    )
    .unwrap();
    e.upload(&Batch::new(5)).unwrap();
    assert_eq!(e.stats(), before);
    assert_eq!(e.upload_buffers(), planes);
}

fn checked_and_fault(device: Device) {
    let e = Executor::new(device.client())
        .unwrap()
        .with_input_upload_mode(InputUploadMode::Batched);
    let schema = Schema::from_fields(
        &[Field::new("x", DataType::I32)],
        &[
            Field::new("one", DataType::I32),
            Field::new("zero", DataType::I32),
        ],
    )
    .unwrap();
    let parameters = Parameters::new()
        .with("one", 1i32)
        .unwrap()
        .with("zero", 0i32)
        .unwrap();
    let query = Pipeline::new()
        .filter(prepare(&(col("x") + param("one")).ge(param("zero")), &schema).unwrap())
        .aggregate("n", Aggregate::CountStar);
    let host = Batch::new(1)
        .with_column("x", ColumnData::I32(&[i32::MAX]))
        .unwrap();
    let estimate = e
        .estimate_pipeline_host(&query, &host, &parameters)
        .unwrap();
    let reject = e.clone().with_budget(ResourceBudget {
        max_device_bytes: estimate.device_bytes - 1,
        ..ResourceBudget::UNLIMITED
    });
    let before = e.stats();
    assert!(matches!(
        reject.execute_pipeline_host(&query, &host, &parameters),
        Err(ExecutionError::Budget(_))
    ));
    assert_eq!(e.stats(), before);
    let exact = e.clone().with_budget(ResourceBudget {
        max_device_bytes: estimate.device_bytes,
        ..ResourceBudget::UNLIMITED
    });
    assert!(matches!(
        exact
            .execute_pipeline_host(&query, &host, &parameters)
            .unwrap()
            .materialize(),
        Err(ExecutionError::IntegerOverflow { row: 0 })
    ));
    let batch = e
        .upload(
            &Batch::new(1)
                .with_column("x", ColumnData::I32(&[7]))
                .unwrap(),
        )
        .unwrap();
    let value = batch.value_handle("x");
    let valid = batch.validity_handle("x");
    crate::selection::completion_tests::reject_output(&e.client, e.settings(), valid);
    assert_eq!(raw(&e.client, value), native(&[7]));
    let nullable_schema =
        Schema::from_fields(&[Field::new("x", DataType::I32).with_nullable(true)], &[]).unwrap();
    let expr = prepare(&col("x"), &nullable_schema).unwrap();
    let output = e.execute_resident(&expr, &batch, &parameters).unwrap();
    drop(batch);
    assert!(matches!(
        output.materialize(),
        Err(ExecutionError::Backend(_))
    ));
}
#[cfg(feature = "cpu")]
#[test]
fn cpu_batched_upload_ownership_offsets_and_results() {
    exercise(Device::cpu().unwrap());
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_batched_upload_ownership_offsets_and_results() {
    exercise(Device::metal(Default::default()).unwrap());
}
#[cfg(feature = "cpu")]
#[test]
fn cpu_batched_upload_preserves_checked_and_backend_errors() {
    checked_and_fault(Device::cpu().unwrap());
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_batched_upload_preserves_checked_and_backend_errors() {
    checked_and_fault(Device::metal(Default::default()).unwrap());
}
