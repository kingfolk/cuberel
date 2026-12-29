//! Every integration test, in one binary. Each binary links DataFusion and
//! CubeCL again, so one per file made a rebuild take many minutes.
//!
//! List new files of this directory here. Run one file's tests with
//! `cargo test --test all FILE::`.
// Files include the helpers they share with the examples.
#![allow(clippy::duplicate_mod, clippy::module_inception)]

mod aggregate_arrow;
mod aggregate_readback;
mod aggregates;
mod arrow_adapter;
mod arrow_bitmap;
mod backends;
mod binding_device;
mod binding_layout;
mod browser_choice;
mod budgets;
mod cli;
mod database;
mod datafusion_acceptance;
mod datafusion_balanced_scans;
mod datafusion_batch_policy;
mod datafusion_batch_sizes;
mod datafusion_capabilities;
mod datafusion_checked_integers;
mod datafusion_choices;
mod datafusion_clustered_aggregate;
mod datafusion_cost_model;
mod datafusion_diagnostics;
mod datafusion_distinct;
mod datafusion_early_groups;
mod datafusion_execution;
mod datafusion_expressions;
mod datafusion_filter_order;
mod datafusion_first_groups;
mod datafusion_first_rows;
mod datafusion_floats;
mod datafusion_fragments;
mod datafusion_fused_aggregate;
mod datafusion_fuzz;
mod datafusion_global;
mod datafusion_global_stored;
mod datafusion_group;
mod datafusion_group_cache;
mod datafusion_group_keys;
mod datafusion_group_storage;
mod datafusion_join;
mod datafusion_join_chains;
mod datafusion_key_bitmaps;
mod datafusion_key_filtered_builds;
mod datafusion_late_columns;
mod datafusion_lifecycle;
mod datafusion_magic_sets;
mod datafusion_memory;
mod datafusion_narrow_columns;
mod datafusion_nested_groups;
mod datafusion_parquet;
mod datafusion_parquet_queries;
mod datafusion_plan_safety;
mod datafusion_prepared;
mod datafusion_profile;
mod datafusion_profiling;
mod datafusion_query_cost;
mod datafusion_radix_aggregate;
mod datafusion_recursion;
mod datafusion_registration;
mod datafusion_result_cache;
mod datafusion_scalar_prepared;
mod datafusion_semi_pushdown;
mod datafusion_shared_subplans;
mod datafusion_slt;
mod datafusion_snapshot;
mod datafusion_stage_capture;
mod datafusion_star;
mod datafusion_string_agg;
mod datafusion_strings;
mod datafusion_times;
mod datafusion_trace;
mod datafusion_windowed;
mod datafusion_windows;
mod expressions;
mod i32;
mod i64;
mod integer_multirow;
mod join;
mod kernel_identity;
mod narrow_storage;
mod nullable;
mod parallel_input_encoding;
mod pipeline;
mod pipeline_arrow;
mod predicates;
mod resident;
mod runtime_expr;
mod select;
mod selected;
mod selected_arrow;
mod selection;
mod sql_matrix;
mod ssb;
mod storage;
mod sum;
mod sum_arrow;
mod three_valued;
mod tpch;
mod tpch_q1;
mod tpch_q6;

// As the programs of this repository have.
#[global_allocator]
static ALLOCATOR: cuberel::Allocator = cuberel::Allocator;

/// Cargo no longer finds the files of this directory itself.
#[test]
fn every_file_is_listed() {
    let listed = include_str!("all.rs");
    let directory = concat!(env!("CARGO_MANIFEST_DIR"), "/tests");
    for entry in std::fs::read_dir(directory).unwrap() {
        let path = entry.unwrap().path();
        let name = path.file_stem().unwrap().to_str().unwrap();
        if path.extension().is_some_and(|e| e == "rs") && name != "all" {
            let line = format!("mod {name};");
            assert!(
                listed.lines().any(|l| l == line),
                "add `{line}` to tests/all.rs"
            );
        }
    }
}
