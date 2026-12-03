use super::reconstructed_prefix_rows;

#[test]
fn prefix_keeps_the_final_short_tail_for_every_supported_row_count() {
    for rows in 0..=crate::prefill_capacity::MAX_ROWS {
        let tiled_rows: usize = (0..rows)
            .step_by(64)
            .map(|offset| (rows - offset).min(64))
            .filter(|&tile| tile > 8)
            .sum();
        assert_eq!(reconstructed_prefix_rows(rows), tiled_rows);
    }
    for (rows, prefix) in [(65, 64), (72, 64), (73, 73), (129, 128), (137, 137)] {
        assert_eq!(reconstructed_prefix_rows(rows), prefix);
    }
}
