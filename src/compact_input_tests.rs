use super::Executor;
use crate::{
    Aggregate, AggregateReadbackMode, AggregateValue, Batch, ColumnData, DataType, ExecutionError,
    Field, FusionMode, HostColumn, InputUploadMode, InputValidityMode, Parameters, Pipeline,
    ResourceBudget, Schema, col, param, prepare,
};
use cubecl::Device;
fn words(client: &cubecl::prelude::Client, h: cubecl::server::Handle) -> Vec<u32> {
    let bytes = client.read_one(h).unwrap();
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| u32::from_ne_bytes(*b))
        .collect()
}
fn exercise(device: Device) {
    let schema = Schema::from_fields(
        &[
            Field::new("x", DataType::I32).with_nullable(true),
            Field::new("y", DataType::I32),
            Field::new("f", DataType::F32).with_nullable(true),
        ],
        &[Field::new("limit", DataType::I32)],
    )
    .unwrap();
    let parameters = Parameters::new().with("limit", 0i32).unwrap();
    let predicate = prepare(&col("x").ge(param("limit")), &schema).unwrap();
    let arg = prepare(&col("y"), &schema).unwrap();
    let fprogram = prepare(&col("f"), &schema).unwrap();
    let pipeline = Pipeline::new()
        .filter(predicate.clone())
        .aggregate("n", Aggregate::CountStar)
        .aggregate("c", Aggregate::Count(arg.clone()))
        .aggregate("s", Aggregate::Sum(arg.clone()))
        .aggregate("min", Aggregate::Min(arg.clone()))
        .aggregate("max", Aggregate::Max(arg));
    for upload in [InputUploadMode::Separate, InputUploadMode::Batched] {
        let mut prior_bitmap_identity = None;
        for rows in [0, 1, 3, 7, 31, 32, 33, 63, 64, 65, 129, 255, 256, 257, 1025] {
            let e = Executor::new(device.client())
                .unwrap()
                .with_input_upload_mode(upload)
                .with_input_validity_mode(InputValidityMode::Compact)
                .with_aggregate_readback_mode(AggregateReadbackMode::Batched);
            let mut x: Vec<_> = (0..rows).map(|i| i as i32 - 64).collect();
            let y: Vec<_> = (0..rows)
                .map(|i| if i % 2 == 0 { i32::MAX } else { i32::MIN })
                .collect();
            let mut xv: Vec<_> = (0..rows).map(|i| u32::from(i % 3 != 1)).collect();
            let special = [0x7fc12345, 0x80000000, 0x7f800000, 0xff800000, 0xffc54321];
            let original_f: Vec<_> = (0..rows).map(|i| special[i % 5]).collect();
            let mut f: Vec<_> = original_f.iter().copied().map(f32::from_bits).collect();
            let mut fv: Vec<_> = (0..rows).map(|i| u32::from(i % 5 != 2)).collect();
            let chosen: Vec<usize> = (0..rows).filter(|&i| xv[i] != 0 && x[i] >= 0).collect();
            let expected_indices: Vec<_> = chosen.iter().map(|&i| i as u32).collect();
            let expected = [
                AggregateValue::Count(chosen.len() as u64),
                AggregateValue::Count(chosen.len() as u64),
                AggregateValue::I64(
                    (!chosen.is_empty()).then(|| chosen.iter().map(|&i| i64::from(y[i])).sum()),
                ),
                AggregateValue::I32(chosen.iter().map(|&i| y[i]).min()),
                AggregateValue::I32(chosen.iter().map(|&i| y[i]).max()),
            ];
            let xflags = xv.clone();
            let fflags = fv.clone();
            let host = Batch::new(rows)
                .with_column(
                    "x",
                    ColumnData::NullableI32 {
                        values: &x,
                        validity: &xv,
                    },
                )
                .unwrap()
                .with_column("y", ColumnData::I32(&y))
                .unwrap()
                .with_column(
                    "f",
                    ColumnData::NullableF32 {
                        values: &f,
                        validity: &fv,
                    },
                )
                .unwrap();
            let mut sizes = vec![rows as u64 * 4; 3];
            for flags in [&xflags, &fflags] {
                if flags.contains(&0) {
                    sizes.push((rows as u64).div_ceil(32) * 4);
                }
            }
            let alignment = e.client.properties().memory.alignment;
            let backing = sizes
                .iter()
                .map(|&n| {
                    if upload == InputUploadMode::Batched {
                        n.div_ceil(alignment) * alignment
                    } else {
                        n
                    }
                })
                .sum::<u64>();
            if backing != 0 {
                let before = e.stats();
                assert!(matches!(
                    e.clone()
                        .with_budget(ResourceBudget {
                            max_device_bytes: backing - 1,
                            ..ResourceBudget::UNLIMITED
                        })
                        .upload(&host),
                    Err(ExecutionError::Budget(_))
                ));
                assert_eq!(before, e.stats());
                assert_eq!(e.upload_buffers(), 0);
            }
            let batch = e
                .clone()
                .with_budget(ResourceBudget {
                    max_device_bytes: backing,
                    ..ResourceBudget::UNLIMITED
                })
                .upload(&host)
                .unwrap();
            assert_eq!(batch.logical_bytes().unwrap(), backing);
            assert_eq!(e.stats().upload_bytes, sizes.iter().sum::<u64>());
            let descriptors = if rows == 0 { 0 } else { sizes.len() as u64 };
            assert_eq!(e.upload_buffers(), descriptors);
            assert_eq!(
                e.stats().upload_calls,
                if rows != 0 && upload == InputUploadMode::Batched {
                    1
                } else {
                    descriptors
                }
            );
            assert_eq!(e.stats().allocation_bytes, backing);
            assert!(batch.columns["y"].validity.is_none());
            if rows != 0 {
                for (name, flags) in [("x", &xflags), ("f", &fflags)] {
                    if flags.contains(&0) {
                        let bitmap = words(&e.client, batch.validity_handle(name));
                        assert_eq!(bitmap.len(), rows.div_ceil(32));
                        for i in 0..rows {
                            assert_eq!((bitmap[i / 32] >> (i % 32)) & 1, flags[i]);
                        }
                        if rows % 32 != 0 {
                            assert_eq!(bitmap.last().unwrap() >> (rows % 32), 0);
                        }
                    } else {
                        assert!(batch.columns[name].validity.is_none());
                    }
                }
                assert_eq!(words(&e.client, batch.value_handle("f")), original_f);
            }
            let input_id = e.resident_kernel_identity(&fprogram, &batch).unwrap();
            assert_eq!(input_id.layout.version(), 5);
            assert_ne!(input_id, e.kernel_identity(&fprogram));
            if fflags.contains(&0) {
                if let Some(prior) = &prior_bitmap_identity {
                    assert_eq!(
                        &input_id, prior,
                        "rows, payload bits and bitmap content must not enter identity"
                    );
                }
                prior_bitmap_identity = Some(input_id);
            }
            drop(host);
            x.fill(0);
            xv.fill(0);
            f.fill(0.);
            fv.fill(0);
            let reference = e.clone().with_input_validity_mode(InputValidityMode::Dense);
            for mode in [FusionMode::Required, FusionMode::Unfused] {
                let pending = reference
                    .execute_pipeline(&pipeline.clone().fusion(mode), &batch, &parameters)
                    .unwrap();
                assert_eq!(pending.estimate().input_bytes, backing);
                assert!(pending.residency_bytes() <= pending.estimate().retained_bytes);
                let clone = pending.clone();
                drop(pending);
                let result = std::thread::spawn(move || clone.materialize())
                    .join()
                    .unwrap()
                    .unwrap();
                assert_eq!(result.row_count, chosen.len() as u32);
                assert_eq!(
                    result
                        .aggregates
                        .into_iter()
                        .map(|a| a.value)
                        .collect::<Vec<_>>(),
                    expected
                );
            }
            let output = reference
                .execute_resident(&fprogram, &batch, &parameters)
                .unwrap()
                .materialize()
                .unwrap();
            let HostColumn::F32(values) = &output[0] else {
                panic!("expected float")
            };
            assert_eq!(values.validity(), fflags);
            assert_eq!(
                values
                    .values()
                    .iter()
                    .map(|v| v.to_bits())
                    .collect::<Vec<_>>(),
                original_f
                    .iter()
                    .zip(&fflags)
                    .map(|(&v, &valid)| if valid != 0 { v } else { 0 })
                    .collect::<Vec<_>>()
            );
            let selected = reference
                .select_resident(&predicate, &batch, &parameters)
                .unwrap();
            drop(batch);
            assert_eq!(
                std::thread::spawn(move || selected.materialize())
                    .join()
                    .unwrap()
                    .unwrap(),
                expected_indices
            );
        }
    }
}
fn checked_and_fault(device: Device) {
    for upload in [InputUploadMode::Separate, InputUploadMode::Batched] {
        let e = Executor::new(device.client())
            .unwrap()
            .with_input_upload_mode(upload)
            .with_input_validity_mode(InputValidityMode::Compact);
        let schema = Schema::from_fields(
            &[Field::new("x", DataType::I32).with_nullable(true)],
            &[
                Field::new("one", DataType::I32),
                Field::new("zero", DataType::I32),
            ],
        )
        .unwrap();
        let p = Parameters::new()
            .with("one", 1i32)
            .unwrap()
            .with("zero", 0i32)
            .unwrap();
        let query = Pipeline::new()
            .filter(prepare(&(col("x") + param("one")).ge(param("zero")), &schema).unwrap())
            .aggregate("n", Aggregate::CountStar);
        for valid in [0, 1] {
            let flags = [valid];
            let host = Batch::new(1)
                .with_column(
                    "x",
                    ColumnData::NullableI32 {
                        values: &[i32::MAX],
                        validity: &flags,
                    },
                )
                .unwrap();
            let estimate = e.estimate_pipeline_host(&query, &host, &p).unwrap();
            let before = e.stats();
            assert!(matches!(
                e.clone()
                    .with_budget(ResourceBudget {
                        max_device_bytes: estimate.device_bytes - 1,
                        ..ResourceBudget::UNLIMITED
                    })
                    .execute_pipeline_host(&query, &host, &p),
                Err(ExecutionError::Budget(_))
            ));
            assert_eq!(before, e.stats());
            for mode in [FusionMode::Required, FusionMode::Unfused] {
                let result = e
                    .execute_pipeline_host(&query.clone().fusion(mode), &host, &p)
                    .unwrap()
                    .materialize();
                if valid == 0 {
                    assert_eq!(
                        result.unwrap().aggregates[0].value,
                        AggregateValue::Count(0)
                    );
                } else {
                    assert!(matches!(
                        result,
                        Err(ExecutionError::IntegerOverflow { row: 0 })
                    ));
                }
            }
        }
        let simple = prepare(&col("x").ge(param("zero")), &schema).unwrap();
        let host = Batch::new(5)
            .with_column(
                "x",
                ColumnData::NullableI32 {
                    values: &[-1, 100, 3, 4, 5],
                    validity: &[1, 0, 1, 1, 1],
                },
            )
            .unwrap();
        // Exact for five rows in one cube; smaller devices add a scan level.
        if e.cube_size() >= 5 {
            let alignment = e.client.properties().memory.alignment;
            let backing = if upload == InputUploadMode::Batched {
                20u64.div_ceil(alignment) * alignment + alignment
            } else {
                24
            };
            let budget = backing + 84;
            let before = e.stats();
            assert!(matches!(
                e.clone()
                    .with_budget(ResourceBudget {
                        max_device_bytes: budget - 1,
                        ..ResourceBudget::UNLIMITED
                    })
                    .select(&simple, &host, &p),
                Err(ExecutionError::Budget(_))
            ));
            assert_eq!(before, e.stats());
            let selected = e
                .clone()
                .with_budget(ResourceBudget {
                    max_device_bytes: budget,
                    ..ResourceBudget::UNLIMITED
                })
                .select(&simple, &host, &p)
                .unwrap();
            assert_eq!(selected.residency().dependency_bytes, backing);
            assert_eq!(selected.materialize().unwrap(), [2, 3, 4]);
        }
        let flags: Vec<_> = (0..33).map(|i| u32::from(i != 0)).collect();
        let batch = e
            .upload(
                &Batch::new(33)
                    .with_column(
                        "x",
                        ColumnData::NullableI32 {
                            values: &[7; 33],
                            validity: &flags,
                        },
                    )
                    .unwrap(),
            )
            .unwrap();
        crate::selection::completion_tests::reject_output(
            &e.client,
            e.settings(),
            batch.validity_handle("x"),
        );
        assert_eq!(words(&e.client, batch.value_handle("x")), vec![7; 33]);
        let output = e
            .execute_resident(&prepare(&col("x"), &schema).unwrap(), &batch, &p)
            .unwrap();
        drop(batch);
        assert!(matches!(
            output.materialize(),
            Err(ExecutionError::Backend(_))
        ));
    }
}
#[cfg(feature = "cpu")]
#[test]
fn cpu_compact_snapshots_tail_ownership_and_results() {
    exercise(Device::cpu().unwrap());
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_compact_snapshots_tail_ownership_and_results() {
    exercise(Device::metal(Default::default()).unwrap());
}
#[cfg(feature = "cpu")]
#[test]
fn cpu_compact_checked_budget_and_backend_errors() {
    checked_and_fault(Device::cpu().unwrap());
}
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_compact_checked_budget_and_backend_errors() {
    checked_and_fault(Device::metal(Default::default()).unwrap());
}
