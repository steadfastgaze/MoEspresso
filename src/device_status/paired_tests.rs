use super::*;

fn flag(status: &DeviceStatus) -> Result<u32> {
    let mut bytes = [0; 4];
    status.flag_buffer().read_bytes(0, &mut bytes)?;
    Ok(u32::from_le_bytes(bytes))
}

#[test]
fn paired_grid_requires_nonempty_spans_and_checked_uint_sum() -> Result<()> {
    assert_eq!(paired_grid(257, 129)?, (257, 386));
    assert_eq!(
        paired_grid(u32::MAX as usize - 1, 1)?,
        (u32::MAX - 1, u32::MAX as usize)
    );
    for (a, b) in [(0, 1), (1, 0), (u32::MAX as usize, 1), (usize::MAX, 1)] {
        assert!(paired_grid(a, b).is_err());
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn compare(
    metal: &Metal,
    reference: &DeviceStatus,
    paired: &DeviceStatus,
    first: &[u16],
    first_count: usize,
    second: &[u16],
    second_count: usize,
    initial: u32,
) -> Result<()> {
    let bytes = |words: &[u16]| -> Vec<u8> { words.iter().flat_map(|v| v.to_le_bytes()).collect() };
    let (a, b) = (bytes(first), bytes(second));
    let x = metal.shared_buffer(a.len())?;
    let y = metal.shared_buffer(b.len())?;
    x.write_bytes(0, &a)?;
    y.write_bytes(0, &b)?;
    reference
        .flag_buffer()
        .write_bytes(0, &initial.to_le_bytes())?;
    paired
        .flag_buffer()
        .write_bytes(0, &initial.to_le_bytes())?;
    let invalid = |words: &[u16]| words.iter().any(|v| v & 0x7f80 == 0x7f80);
    let expected =
        initial | u32::from(invalid(&first[..first_count]) || invalid(&second[..second_count]));
    let mut batch = metal.batch()?;
    reference.encode_bf16_count(&mut batch, &x, first_count)?;
    reference.encode_bf16_count(&mut batch, &y, second_count)?;
    paired.encode_bf16_pair(&mut batch, &x, first_count, &y, second_count)?;
    assert!(paired.check().is_err());
    assert!(paired.reset().is_err());
    assert!(x.check_host_access(0, a.len()).is_err());
    assert!(y.check_host_access(0, b.len()).is_err());
    batch.submit().wait()?;
    assert_eq!(flag(reference)?, expected);
    assert_eq!(flag(paired)?, expected);
    let mut actual_a = vec![0; a.len()];
    let mut actual_b = vec![0; b.len()];
    x.read_bytes(0, &mut actual_a)?;
    y.read_bytes(0, &mut actual_b)?;
    assert_eq!(actual_a, a);
    assert_eq!(actual_b, b);
    Ok(())
}

#[test]
fn paired_masks_match_single_checks_with_sticky_bits_and_inactive_tails() -> Result<()> {
    let metal = Metal::new()?;
    let reference = DeviceStatus::new(&metal)?;
    let paired = DeviceStatus::new(&metal)?;
    let finite = [0, 0x8000, 1, 0x8001, 0x7f7f, 0xff7f];
    for (first_count, second_count) in [(1, 1), (3, 5), (129, 257), (2560, 512)] {
        let words = |count: usize| -> Vec<u16> {
            let mut words: Vec<_> = (0..count).map(|i| finite[i % finite.len()]).collect();
            words.extend([0x7f80, 0x7fc1]);
            words
        };
        let (first, second) = (words(first_count), words(second_count));
        for initial in [0, 0x21] {
            compare(
                &metal,
                &reference,
                &paired,
                &first,
                first_count,
                &second,
                second_count,
                initial,
            )?;
        }
        for bad in [0x7f80, 0xff80, 0x7fc1, 0x7f81] {
            for (a_at, b_at) in [
                (Some(0), None),
                (Some(first_count - 1), None),
                (None, Some(0)),
                (None, Some(second_count - 1)),
                (Some(0), Some(0)),
            ] {
                let mut a = first.clone();
                let mut b = second.clone();
                if let Some(at) = a_at {
                    a[at] = bad;
                }
                if let Some(at) = b_at {
                    b[at] = bad;
                }
                compare(
                    &metal,
                    &reference,
                    &paired,
                    &a,
                    first_count,
                    &b,
                    second_count,
                    0x20,
                )?;
            }
        }
    }
    Ok(())
}

#[test]
fn paired_checks_preserve_alias_reservations_cancellation_and_extent_errors() -> Result<()> {
    let metal = Metal::new()?;
    let status = DeviceStatus::new(&metal)?;
    let values = metal.shared_buffer(16)?;
    values.write_bytes(0, &[0; 16])?;
    let encode = |batch: &mut Batch, first, second| {
        status.encode_bf16_pair(batch, &values, first, &values, second)
    };
    for (first, second) in [(0, 1), (1, 0), (9, 1), (1, 9)] {
        let mut batch = metal.batch()?;
        assert!(encode(&mut batch, first, second).is_err());
        values.check_host_access(0, 16)?;
        status.reset()?;
    }
    let mut canceled = metal.batch()?;
    encode(&mut canceled, 3, 3)?;
    assert!(values.write_bytes(0, &[0; 2]).is_err());
    assert!(status.check().is_err());
    drop(canceled);
    assert_eq!(flag(&status)?, 0);
    values.check_host_access(0, 16)?;
    let mut batch = metal.batch()?;
    encode(&mut batch, 3, 3)?;
    let flight = batch.submit();
    assert!(status.reset().is_err());
    flight.wait()?;
    status.check()?;
    let other = Metal::new()?;
    let foreign = other.shared_buffer(16)?;
    foreign.write_bytes(0, &[0; 16])?;
    let mut batch = metal.batch()?;
    assert!(
        status
            .encode_bf16_pair(&mut batch, &values, 1, &foreign, 1)
            .is_err()
    );
    values.check_host_access(0, 16)?;
    status.check()?;
    Ok(())
}
