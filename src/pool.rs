//! 同じ仕事を全スレッドで同時に走らせる。1回の計算が短いので、待つ間は眠らずに回り続ける。
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering::*};
use std::thread::{JoinHandle, Thread};

type Job = *const (dyn Fn(usize) + Sync);

struct Shared {
    /// 仕事の番号。増えたら、`job` を1回走らせる
    epoch: AtomicUsize,
    job: std::cell::UnsafeCell<Option<Job>>,
    left: AtomicUsize,
    panicked: AtomicBool,
    stop: AtomicBool,
}

// SAFETY: jobは、全員が前の仕事を終えて(left == 0)、epochを増やす前にだけ書き換える。
unsafe impl Sync for Shared {}
unsafe impl Send for Shared {}

pub struct Pool {
    shared: Arc<Shared>,
    workers: Vec<(Thread, Option<JoinHandle<()>>)>,
}

impl Pool {
    pub fn new(threads: usize) -> Pool {
        let shared = Arc::new(Shared {
            epoch: AtomicUsize::new(0),
            job: None.into(),
            left: AtomicUsize::new(0),
            panicked: AtomicBool::new(false),
            stop: AtomicBool::new(false),
        });
        let workers = (1..threads.max(1))
            .map(|id| {
                let shared = shared.clone();
                let handle = std::thread::spawn(move || worker(id, &shared));
                (handle.thread().clone(), Some(handle))
            })
            .collect();
        Pool { shared, workers }
    }

    pub fn threads(&self) -> usize {
        self.workers.len() + 1
    }

    /// 0番からthreads-1番までのスレッドで `job` を走らせ、全員が終わるのを待つ。
    pub fn run(&mut self, job: &(dyn Fn(usize) + Sync)) {
        if self.workers.is_empty() {
            return job(0);
        }
        let s = &*self.shared;
        // SAFETY: 全員が終わるまでこの関数から戻らないので、jobの寿命は足りる。
        unsafe { *s.job.get() = Some(std::mem::transmute::<*const (dyn Fn(usize) + Sync + '_), Job>(job)) };
        s.left.store(self.workers.len(), Relaxed);
        s.epoch.fetch_add(1, SeqCst);
        for (thread, _) in &self.workers {
            thread.unpark();
        }
        // ここでのパニックは、仲間がjobを使っている間に巻き戻ると危ないので、待ってから投げ直す。
        let mine = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(0)));
        wait(|| s.left.load(Acquire) == 0);
        if let Err(panic) = mine {
            std::panic::resume_unwind(panic);
        }
        assert!(!s.panicked.load(Relaxed), "計算のスレッドが止まりました");
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        self.shared.stop.store(true, SeqCst);
        self.shared.epoch.fetch_add(1, SeqCst);
        for (thread, handle) in &mut self.workers {
            thread.unpark();
            let _ = handle.take().map(JoinHandle::join);
        }
    }
}

fn worker(id: usize, s: &Shared) {
    let mut seen = 0;
    loop {
        // 次のトークンはすぐ来るので少し回って待ち、来なければ眠る。
        let mut spins = 0;
        while s.epoch.load(Acquire) == seen {
            spins += 1;
            if spins < 20_000 { std::hint::spin_loop() } else { std::thread::park() }
        }
        seen += 1;
        if s.stop.load(SeqCst) {
            return;
        }
        // SAFETY: epochが増えたあとは、leftを減らすまでjobは書き換わらず、中身も生きている。
        let job = unsafe { &*(*s.job.get()).expect("仕事がある") };
        if std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| job(id))).is_err() {
            s.panicked.store(true, Relaxed);
        }
        s.left.fetch_sub(1, Release);
    }
}

fn wait(done: impl Fn() -> bool) {
    let mut spins = 0u32;
    while !done() {
        spins += 1;
        // コアよりスレッドが多いときは、相手に譲らないと進まない。
        if spins.is_multiple_of(4096) { std::thread::yield_now() } else { std::hint::spin_loop() }
    }
}

/// 全員がそろうまで待つ。
pub struct Barrier {
    threads: usize,
    count: AtomicUsize,
    round: AtomicUsize,
}

impl Barrier {
    pub fn new(threads: usize) -> Barrier {
        Barrier { threads, count: AtomicUsize::new(0), round: AtomicUsize::new(0) }
    }

    pub fn wait(&self) {
        if self.threads == 1 {
            return;
        }
        let round = self.round.load(Relaxed);
        if self.count.fetch_add(1, AcqRel) + 1 == self.threads {
            self.count.store(0, Relaxed);
            self.round.store(round.wrapping_add(1), Release);
        } else {
            wait(|| self.round.load(Acquire) != round);
        }
    }
}
