//! TurboQuant KV on the HIP backend: `kv_store_turbo` on the card, read back, checked against the CPU
//! reference nibbles and reconstruction-corrected norm, and dequantized back to the input direction.
//! Its own process: the kernel module is compiled per KV mode and the mode is read by `Gpu::new`.

mod common;
use common::{down, up};
use rusting_strata::backend::Backend;
use rusting_strata::hip::Gpu;
use rusting_strata::kv_turbo;

#[test]
fn hip_turbo4_store_matches_the_cpu_reference() {
    unsafe {
        std::env::set_var("STRATA_KV_K", "turbo4");
        std::env::set_var("STRATA_KV_V", "turbo4");
    }
    let Ok(gpu) = Gpu::new(0) else { eprintln!("SKIP: no HIP device"); return };
    let g: &dyn Backend = &gpu;
    assert_eq!(g.kv_words(128), 36, "a turbo4 row of 128 values is 36 u16 words");
    assert_eq!(g.kv_words(256) - g.kv_words(128), 36, "the second WHT group of a 256 row costs the same");

    let hd = 128usize;
    let k: Vec<f32> = (0..hd).map(|i| ((i as f32 * 0.7548777).fract() - 0.5) * 4.0).collect();
    let v: Vec<f32> = (0..hd).map(|i| ((i as f32 * 1.1754).fract() - 0.5) * 3.0).collect();
    let dk = up(g, &k);
    let dv = up(g, &v);
    let zero = up(g, &[0i32, 0i32]); // two ints: the kernel reads step[2*t] per token, and t == 1 here
    let kc = g.alloc(2 * g.kv_words(hd)).unwrap();
    let vc = g.alloc(2 * g.kv_words(hd)).unwrap();
    g.kv_store(dk.addr(), dv.addr(), kc.addr(), vc.addr(), hd, 1, zero.addr(), hd).unwrap();
    g.sync().unwrap();
    let row = down::<u16>(g, &kc);

    // CPU reference: rotate into the TurboQuant domain and quantize the unit vector.
    let mut x = [0f32; 128];
    x.copy_from_slice(&k);
    let l2 = (x.iter().map(|v| v * v).sum::<f32>()).sqrt();
    for v in x.iter_mut() { *v /= l2; }
    kv_turbo::rotate_forward(&mut x);
    let (codes, unit_norm) = kv_turbo::quantize4(&x, 1.0);
    let mut want: Vec<u16> = (0..32).map(|w| codes[2 * w] as u16 | (codes[2 * w + 1] as u16) << 8).collect();
    // The kernel stores `||k|| / ||reconstructed||`: dequantizing yields the raw-scale value, not the unit one.
    want.push(half::f16::from_f32(unit_norm * l2).to_bits());
    assert_eq!(&row[..33], &want[..], "stored row differs from the CPU TurboQuant encode (32 nibble words + norm)");
    let stored_norm = half::f16::from_bits(row[32]).to_f32();

    // Dequantize the card's bytes (centroids times the stored norm, then inverse rotation) and compare
    // against the unit input direction: the round trip is what decode sees.
    let mut got = kv_turbo::dequantize4(&codes, stored_norm);
    kv_turbo::rotate_inverse(&mut got);
    let dot: f32 = got.iter().zip(&k).map(|(a, b)| a * b).sum();
    let cos = dot / (l2 * got.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-9));
    assert!(cos > 0.99, "turbo4 round trip cosine {cos:.4} too low over a 128-value row");
}
