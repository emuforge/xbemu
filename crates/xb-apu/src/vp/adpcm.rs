//! Xbox 4-bit IMA ADPCM block decoder.
//!
//! Each Xbox ADPCM block is self-contained (a 4-byte header per channel followed
//! by 4-byte channel-interleaved chunks of 4-bit nibbles) and decodes to
//! interleaved signed 16-bit PCM samples, as the reference does.

/// Byte size of a standard mono Xbox IMA ADPCM block (4-byte header + 32 data bytes).
#[cfg(test)]
pub const ADPCM_BLOCK_BYTES_MONO: usize = 36;

/// Byte size of a standard stereo Xbox IMA ADPCM block (8-byte header + 64 data bytes).
#[cfg(test)]
pub const ADPCM_BLOCK_BYTES_STEREO: usize = 72;

/// Number of composite PCM samples decoded from a standard 36/72-byte Xbox ADPCM block.
#[cfg(test)]
pub const ADPCM_DECODED_SAMPLES_PER_BLOCK: usize = 65;

/// IMA ADPCM step-size lookup table (89 entries).
const STEP_TABLE: [u16; 89] = [
    7, 8, 9, 10, 11, 12, 13, 14, 16, 17, 19, 21, 23, 25, 28, 31, 34, 37, 41, 45, 50, 55, 60, 66,
    73, 80, 88, 97, 107, 118, 130, 143, 157, 173, 190, 209, 230, 253, 279, 307, 337, 371, 408, 449,
    494, 544, 598, 658, 724, 796, 876, 963, 1060, 1166, 1282, 1411, 1552, 1707, 1878, 2066, 2272,
    2499, 2749, 3024, 3327, 3660, 4026, 4428, 4871, 5358, 5894, 6484, 7132, 7845, 8630, 9493,
    10442, 11487, 12635, 13899, 15289, 16818, 18500, 20350, 22385, 24623, 27086, 29794, 32767,
];

/// Step-index adjustment table indexed by the lower 3 bits of each 4-bit ADPCM nibble.
const INDEX_TABLE: [i8; 8] = [-1, -1, -1, -1, 2, 4, 6, 8];

/// Decodes a single 4-bit IMA ADPCM nibble, updating the predictor and step index.
#[inline]
fn decode_nibble(nibble: u8, pcm: &mut i32, index: &mut i32) -> i16 {
    let step = i32::from(STEP_TABLE[*index as usize]);
    let mut delta = step >> 3;

    if (nibble & 1) != 0 {
        delta += step >> 2;
    }
    if (nibble & 2) != 0 {
        delta += step >> 1;
    }
    if (nibble & 4) != 0 {
        delta += step;
    }
    if (nibble & 8) != 0 {
        delta = -delta;
    }

    *pcm = (*pcm + delta).clamp(-32_768, 32_767);
    *index = (*index + i32::from(INDEX_TABLE[(nibble & 0x7) as usize])).clamp(0, 88);
    *pcm as i16
}

/// Decodes one complete Xbox IMA ADPCM block into interleaved signed 16-bit PCM samples.
///
/// `channels` must be `1` (mono) or `2` (stereo). Returns the number of decoded composite
/// samples (total written `i16` values divided by `channels`), or `0` if the input block is
/// too short, has an invalid header (`index > 88` or non-zero reserved byte), or `outbuf`
/// cannot hold the decoded block.
pub fn adpcm_decode_block(outbuf: &mut [i16], inbuf: &[u8], channels: usize) -> usize {
    if channels == 0 || channels > 2 {
        return 0;
    }
    let header_bytes = channels * 4;
    if inbuf.len() < header_bytes {
        return 0;
    }

    let chunks = (inbuf.len() - header_bytes) / (channels * 4);
    let samples = 1 + chunks * 8;
    if outbuf.len() < samples * channels {
        return 0;
    }

    let mut pcmdata = [0_i32; 2];
    let mut index = [0_i32; 2];

    for ch in 0..channels {
        let off = ch * 4;
        let init_pcm = i16::from_le_bytes([inbuf[off], inbuf[off + 1]]);
        let init_idx = inbuf[off + 2];
        let reserved = inbuf[off + 3];

        // Reject out-of-range step indices (> 88, including values >= 128 which are negative
        // when interpreted as signed 8-bit) or non-zero reserved header byte.
        if init_idx > 88 || reserved != 0 {
            return 0;
        }

        pcmdata[ch] = i32::from(init_pcm);
        index[ch] = i32::from(init_idx);
        outbuf[ch] = init_pcm;
    }

    let mut in_pos = header_bytes;
    let mut chunk_out = channels;

    for _ in 0..chunks {
        for ch in 0..channels {
            let ch_out = chunk_out + ch;
            for i in 0..4 {
                let byte = inbuf[in_pos];
                in_pos += 1;

                let lo = decode_nibble(byte & 0x0F, &mut pcmdata[ch], &mut index[ch]);
                outbuf[ch_out + (i * 2) * channels] = lo;

                let hi = decode_nibble(byte >> 4, &mut pcmdata[ch], &mut index[ch]);
                outbuf[ch_out + (i * 2 + 1) * channels] = hi;
            }
        }
        chunk_out += channels * 8;
    }

    samples
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mono_block_decodes_header_and_65_samples() {
        // Initial predictor 1000, step index 10 (step = 19), 32 bytes of nibbles.
        let mut block = [0u8; ADPCM_BLOCK_BYTES_MONO];
        block[0..2].copy_from_slice(&1000_i16.to_le_bytes());
        block[2] = 10;
        block[3] = 0;
        // First byte: low nibble = 0x7 (+step + step/2 + step/4 + step/8), high nibble = 0x8 (-step/8)
        block[4] = 0x87;

        let mut out = [0_i16; ADPCM_DECODED_SAMPLES_PER_BLOCK];
        let count = adpcm_decode_block(&mut out, &block, 1);
        assert_eq!(count, ADPCM_DECODED_SAMPLES_PER_BLOCK);
        assert_eq!(out[0], 1000);

        // Step 10 is 19: delta = (19>>3) + (19>>2) + (19>>1) + 19 = 2 + 4 + 9 + 19 = 34.
        // Index becomes 10 + 8 = 18 (step = 41).
        assert_eq!(out[1], 1034);
        // High nibble 0x8: delta = -(41>>3) = -5 -> 1034 - 5 = 1029.
        assert_eq!(out[2], 1029);
    }

    #[test]
    fn stereo_block_interleaves_channels_independently() {
        let mut block = [0u8; ADPCM_BLOCK_BYTES_STEREO];
        // Left header: pcm = 500, index = 0 (step = 7).
        block[0..2].copy_from_slice(&500_i16.to_le_bytes());
        block[2] = 0;
        // Right header: pcm = -500, index = 20 (step = 50).
        block[4..6].copy_from_slice(&(-500_i16).to_le_bytes());
        block[6] = 20;

        // First chunk: 4 bytes for left (offsets 8..12), 4 bytes for right (offsets 12..16).
        block[8] = 0x04; // Left nibbles: 4 (+7 + 0 = +7), 0 (+0)
        block[12] = 0x0C; // Right nibbles: 0xC (-(50 + 6) = -56), 0 (+(step[22]>>3))

        let mut out = [0_i16; ADPCM_DECODED_SAMPLES_PER_BLOCK * 2];
        let count = adpcm_decode_block(&mut out, &block, 2);
        assert_eq!(count, ADPCM_DECODED_SAMPLES_PER_BLOCK);

        // Header samples (frame 0).
        assert_eq!(out[0], 500);
        assert_eq!(out[1], -500);

        // Frame 1: left = 500 + (7>>3) + 7 = 507; right = -500 - ((50>>3) + 50) = -556.
        assert_eq!(out[2], 507);
        assert_eq!(out[3], -556);

        // Frame 2: left index became 0+2=2 (step=9), nibble 0 -> +1 => 508;
        // right index became 20+2=22 (step=60), nibble 0 -> +(60>>3)=+7 => -549.
        assert_eq!(out[4], 508);
        assert_eq!(out[5], -549);
    }

    #[test]
    fn decoder_clamps_pcm_and_index_bounds() {
        let mut block = [0u8; 8];
        // Near +32767 with max step index 88 (step = 32767).
        block[0..2].copy_from_slice(&32_000_i16.to_le_bytes());
        block[2] = 88;
        // Positive max step (0x7), then negative max step twice (0xF, 0xF).
        block[4] = 0xF7;
        block[5] = 0xFF;

        let mut out = [0_i16; 9];
        assert_eq!(adpcm_decode_block(&mut out, &block, 1), 9);
        assert_eq!(out[0], 32_000);
        assert_eq!(out[1], 32_767);
        // From 32767, delta = -(32767 + 16383 + 8191 + 4095) = -61436 -> 32767 - 61436 = -28669.
        assert_eq!(out[2], -28_669);
        // Next negative max step saturates at -32768.
        assert_eq!(out[3], -32_768);
    }

    #[test]
    fn decoder_rejects_invalid_headers_and_sizes() {
        let mut out = [0_i16; 130];

        // Too short for header.
        assert_eq!(adpcm_decode_block(&mut out, &[0u8; 3], 1), 0);
        assert_eq!(adpcm_decode_block(&mut out, &[0u8; 7], 2), 0);

        // Invalid channel counts.
        assert_eq!(adpcm_decode_block(&mut out, &[0u8; 36], 0), 0);
        assert_eq!(adpcm_decode_block(&mut out, &[0u8; 36], 3), 0);

        // Out-of-range index (> 88 and >= 128).
        let mut bad_idx = [0u8; 36];
        bad_idx[2] = 89;
        assert_eq!(adpcm_decode_block(&mut out, &bad_idx, 1), 0);
        bad_idx[2] = 0x80;
        assert_eq!(adpcm_decode_block(&mut out, &bad_idx, 1), 0);

        // Non-zero reserved byte.
        let mut bad_res = [0u8; 36];
        bad_res[3] = 1;
        assert_eq!(adpcm_decode_block(&mut out, &bad_res, 1), 0);

        // Output buffer too small.
        let mut small_out = [0_i16; 64];
        assert_eq!(adpcm_decode_block(&mut small_out, &[0u8; 36], 1), 0);
    }
}
