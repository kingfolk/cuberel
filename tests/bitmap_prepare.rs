use cuberel::abi::{BINDING_ABI_VERSION, BITMAP_LOOKUP_ABI_VERSION, BindingLayout, BufferSource};
use cuberel::{DataType, Error, Expr, ExprId, ExprNode, Schema, col, prepare};
use std::sync::Arc;

#[test]
fn bitmap_preparation_checks_types_references_and_abi() {
    for ty in [DataType::F32, DataType::I64] {
        let schema = Schema::new(&[("x", ty)], &[]).unwrap();
        assert!(matches!(prepare(&col("x").in_bitmap(vec![1]), &schema),
            Err(Error::OperandTypeMismatch { expected: DataType::I32, actual, .. }) if actual == ty));
    }
    let schema = Schema::new(&[("x", DataType::I32)], &[]).unwrap();
    let invalid = Expr::from_nodes(
        vec![ExprNode::BitmapContains(ExprId::new(0), Arc::from([1u32]))],
        ExprId::new(0),
    );
    assert!(matches!(
        prepare(&invalid, &schema),
        Err(Error::InvalidReference { .. })
    ));
    let program = prepare(&col("x").in_bitmap(Vec::<u32>::new()), &schema).unwrap();
    assert_eq!(&*program.bitmap_tables()[0], &[0]);
    let layout = BindingLayout::new(&program);
    assert_eq!(layout.version(), BITMAP_LOOKUP_ABI_VERSION);
    assert_eq!(
        layout
            .buffers()
            .iter()
            .filter(|s| matches!(s.source(), BufferSource::Bitmap(_)))
            .count(),
        1
    );
    let plain = prepare(&col("x"), &schema).unwrap();
    assert_eq!(BindingLayout::new(&plain).version(), BINDING_ABI_VERSION);
    // Arena composition rebases the lookup operand, not its immutable payload.
    let composed = col("x").in_bitmap(vec![1]).or(col("x").in_bitmap(vec![2]));
    assert_eq!(
        prepare(&composed, &schema).unwrap().bitmap_tables().len(),
        2
    );
}
