#![cfg(all(feature = "arrow", any(feature = "cpu", feature = "metal")))]
use arrow_array::{Array, StringViewArray, builder::StringViewBuilder};
use cuberel::{Executor, ResourceBudget};

fn views(values: &[Option<&str>]) -> StringViewArray {
    let mut builder = StringViewBuilder::new().with_fixed_block_size(32);
    for value in values {
        builder.append_option(*value);
    }
    builder.finish()
}

fn oracle(input: &StringViewArray, literal: &str) -> Vec<Option<bool>> {
    input
        .iter()
        .map(|value| value.map(|value| value == literal))
        .collect()
}

fn check_literal(
    executor: &Executor,
    uploaded: &cuberel::DeviceUtf8ViewColumn,
    expected: &[Option<bool>],
    literal: &str,
    expected_literal_upload: Option<u64>,
) {
    let before = executor.stats();
    let result = executor.equal_utf8_view(uploaded, literal).unwrap();
    let after = executor.stats();
    assert_eq!(
        result.iter().collect::<Vec<_>>(),
        expected,
        "literal={literal:?}"
    );
    if let Some(bytes) = expected_literal_upload {
        assert_eq!(
            after.upload_bytes - before.upload_bytes,
            bytes,
            "literal={literal:?}"
        );
    }
    assert_eq!(
        after.kernel_launches - before.kernel_launches,
        1,
        "no native equality kernel for {literal:?}"
    );
}

fn exercise(executor: Executor) {
    let content = "same-long-content-at-unique-view-offsets";
    let values = [
        Some("slice-prefix"),
        None,
        Some(""),
        Some("four"),
        Some("12345678"),
        Some("abcdefghijkl"),
        Some("abcdefghijklm"),
        Some("ab\0d"),
        Some("猫🐈"),
        Some("prefix-common-long-tail-A"),
        Some("prefix-common-long-tail-B"),
        Some(content),
        Some("buffer-filler-long-enough-to-roll"),
        Some(content),
        Some("same-long-content-at-unique-view-offsets"),
    ];
    let source = views(&values);
    assert!(
        source.data_buffers().len() > 1,
        "fixed-size builder should create multiple data buffers"
    );
    let sliced = source.slice(1, source.len() - 1);
    let expected_empty = oracle(&sliced, "");
    let expected_short = oracle(&sliced, "four");
    let expected_eight = oracle(&sliced, "12345678");
    let expected_twelve = oracle(&sliced, "abcdefghijkl");
    let expected_thirteen = oracle(&sliced, "abcdefghijklm");
    let expected_same_shape = oracle(&sliced, "nope");
    let expected_tail_a = oracle(&sliced, "prefix-common-long-tail-A");
    let expected_tail_b = oracle(&sliced, "prefix-common-long-tail-B");
    let expected_repeated_long = oracle(&sliced, content);
    let expected_nul = oracle(&sliced, "ab\0d");
    let expected_unicode = oracle(&sliced, "猫🐈");
    let uploaded = executor.upload_utf8_view(&sliced).unwrap();
    drop(source);
    drop(sliced);

    check_literal(&executor, &uploaded, &expected_empty, "", Some(28));
    check_literal(&executor, &uploaded, &expected_short, "four", Some(28));
    check_literal(&executor, &uploaded, &expected_eight, "12345678", Some(28));
    check_literal(
        &executor,
        &uploaded,
        &expected_twelve,
        "abcdefghijkl",
        Some(28),
    );
    check_literal(
        &executor,
        &uploaded,
        &expected_thirteen,
        "abcdefghijklm",
        None,
    );
    check_literal(&executor, &uploaded, &expected_same_shape, "nope", Some(28));
    check_literal(
        &executor,
        &uploaded,
        &expected_tail_a,
        "prefix-common-long-tail-A",
        None,
    );
    check_literal(
        &executor,
        &uploaded,
        &expected_tail_b,
        "prefix-common-long-tail-B",
        None,
    );
    check_literal(&executor, &uploaded, &expected_repeated_long, content, None);
    check_literal(&executor, &uploaded, &expected_nul, "ab\0d", Some(28));
    check_literal(&executor, &uploaded, &expected_unicode, "猫🐈", Some(28));

    // A failed one-byte-under request must not submit kernels or mutate stats.
    let budget_source = views(&[Some("budgeted long view payload")]);
    let before_measure = executor.stats();
    let measured_column = executor.upload_utf8_view(&budget_source).unwrap();
    let after_measure = executor.stats();
    let bytes = after_measure.allocation_bytes - before_measure.allocation_bytes;
    assert!(bytes > 0);
    drop(measured_column);
    drop(budget_source);
    let rejected = executor.clone().with_budget(ResourceBudget {
        max_device_bytes: bytes - 1,
        ..ResourceBudget::UNLIMITED
    });
    let before_reject = rejected.stats();
    assert!(
        rejected
            .upload_utf8_view(&views(&[Some("budgeted long view payload")]))
            .is_err()
    );
    assert_eq!(rejected.stats(), before_reject);
    assert_eq!(executor.stats(), before_reject);

    let before = executor.stats();
    let expected = executor.equal_utf8_view(&uploaded, "four").unwrap();
    let new_bytes = executor.stats().allocation_bytes - before.allocation_bytes;
    let required = uploaded.device_bytes() + new_bytes;
    let limited = executor.clone().with_budget(ResourceBudget {
        max_device_bytes: required - 1,
        ..ResourceBudget::UNLIMITED
    });
    let before = limited.stats();
    assert!(limited.equal_utf8_view(&uploaded, "four").is_err());
    assert_eq!(limited.stats(), before);
    let exact = executor.clone().with_budget(ResourceBudget {
        max_device_bytes: required,
        ..ResourceBudget::UNLIMITED
    });
    assert_eq!(exact.equal_utf8_view(&uploaded, "four").unwrap(), expected);

    // Differently aligned long payload offsets, including complete equality
    // after an identical prefix and a mismatch at the very last byte.
    let strings = [
        "abcdefghijklm",
        "abcdefghijklmN",
        "abcdefghijklmNO",
        "abcdefghijklm",
        "abcdefghijklmNP",
    ];
    let mut builder = StringViewBuilder::new().with_fixed_block_size(1024);
    for value in strings {
        builder.append_value(value);
    }
    let aligned = builder.finish();
    let column = executor.upload_utf8_view(&aligned).unwrap();
    for literal in strings {
        assert_eq!(
            executor
                .equal_utf8_view(&column, literal)
                .unwrap()
                .iter()
                .collect::<Vec<_>>(),
            oracle(&aligned, literal)
        );
    }

    let too_many: Vec<String> = (0..9)
        .map(|n| format!("long-unique-value-{n:02}"))
        .collect();
    let too_many = views(
        &too_many
            .iter()
            .map(|s| Some(s.as_str()))
            .collect::<Vec<_>>(),
    );
    assert!(too_many.data_buffers().len() > 8);
    let before = executor.stats();
    assert!(executor.upload_utf8_view(&too_many).is_err());
    assert_eq!(executor.stats(), before);

    let empty = views(&[]);
    let before_empty = executor.stats();
    let empty_device = executor.upload_utf8_view(&empty).unwrap();
    let empty_output = executor.equal_utf8_view(&empty_device, "").unwrap();
    assert!(empty_output.is_empty());
    let after_empty = executor.stats();
    assert_eq!(after_empty.kernel_launches, before_empty.kernel_launches);
    assert_eq!(after_empty.allocation_calls, before_empty.allocation_calls);
    assert_eq!(after_empty.allocation_bytes, before_empty.allocation_bytes);
}

#[cfg(feature = "cpu")]
#[test]
fn cpu_utf8_view_native_equality() {
    exercise(Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap());
}

#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_utf8_view_native_equality() {
    exercise(Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap());
}

#[cfg(all(feature = "cpu", feature = "metal", target_vendor = "apple"))]
#[test]
fn utf8_view_rejects_foreign_client_before_submission() {
    let cpu = Executor::new(cubecl::Device::cpu().unwrap().client()).unwrap();
    let metal = Executor::new(cubecl::Device::metal(Default::default()).unwrap().client()).unwrap();
    let column = cpu.upload_utf8_view(&views(&[Some("foreign")])).unwrap();
    let before = metal.stats();
    assert!(matches!(
        metal.equal_utf8_view(&column, "foreign"),
        Err(cuberel::ExecutionError::ForeignDeviceBatch)
    ));
    assert_eq!(metal.stats(), before);
}
