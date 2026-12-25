//! 大きな配列の置き場。Linuxでは、住所の変換を減らすため、2 MBのページに載せてもらう。
use std::alloc::{Layout, alloc_zeroed, dealloc, handle_alloc_error};
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;

/// 0で埋めた配列。長さは変えられない
pub struct Buffer<T>(NonNull<T>, usize);

/// すべてのビットが0でも正しい値になる型
///
/// # Safety
/// 上の条件を満たし、解放のときにすることがない型だけに付ける。
pub unsafe trait Zero: Copy {}
unsafe impl Zero for f32 {}
unsafe impl Zero for [i8; 256] {}

// SAFETY: Vec<T>と同じく、中身を1つだけで持っている。
unsafe impl<T: Send> Send for Buffer<T> {}
unsafe impl<T: Sync> Sync for Buffer<T> {}

fn layout<T>(len: usize) -> Layout {
    let bytes = len.max(1).checked_mul(size_of::<T>()).expect("大きすぎる配列");
    let page = if bytes >= 1 << 21 { 1 << 21 } else { 64 };
    Layout::from_size_align(bytes, page).expect("大きすぎる配列").pad_to_align()
}

impl<T: Zero> Buffer<T> {
    pub fn new(len: usize) -> Self {
        let layout = layout::<T>(len);
        // SAFETY: 大きさは0にならない。
        let p = unsafe { alloc_zeroed(layout) };
        let Some(p) = NonNull::new(p) else { handle_alloc_error(layout) };
        #[cfg(target_os = "linux")]
        if layout.align() > 64 {
            unsafe extern "C" {
                fn madvise(p: *mut u8, bytes: usize, advice: i32) -> i32;
            }
            // SAFETY: 自分の領域に、MADV_HUGEPAGE(14)の希望を伝えるだけ。断られても困らない。
            unsafe { madvise(p.as_ptr(), layout.size(), 14) };
        }
        Buffer(p.cast(), len)
    }
}

impl<T> Drop for Buffer<T> {
    fn drop(&mut self) {
        // SAFETY: newで同じ大きさを確保した。
        unsafe { dealloc(self.0.as_ptr().cast(), layout::<T>(self.1)) }
    }
}

impl<T> Deref for Buffer<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: newで確保して0で埋めた、len個の並び。
        unsafe { std::slice::from_raw_parts(self.0.as_ptr(), self.1) }
    }
}

impl<T> DerefMut for Buffer<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: 同上。
        unsafe { std::slice::from_raw_parts_mut(self.0.as_ptr(), self.1) }
    }
}
