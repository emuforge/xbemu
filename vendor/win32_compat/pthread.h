#ifndef XB_WIN32_PTHREAD_H
#define XB_WIN32_PTHREAD_H

#include "xb_win32_clock.h"
#include <stdlib.h>

typedef SRWLOCK pthread_mutex_t;
typedef int pthread_mutexattr_t;
#define PTHREAD_MUTEX_INITIALIZER SRWLOCK_INIT

typedef CONDITION_VARIABLE pthread_cond_t;
typedef int pthread_condattr_t;
#define PTHREAD_COND_INITIALIZER CONDITION_VARIABLE_INIT

typedef INIT_ONCE pthread_once_t;
#define PTHREAD_ONCE_INIT INIT_ONCE_STATIC_INIT

typedef struct xb_pthread_handle {
    HANDLE h;
    void *ret;
    void *(*fn)(void *);
    void *arg;
    int detached;
} xb_pthread_handle;

typedef xb_pthread_handle *pthread_t;

typedef struct pthread_attr_t {
    size_t stack_size;
} pthread_attr_t;

static inline int pthread_mutex_init(pthread_mutex_t *m, const pthread_mutexattr_t *a)
{
    (void)a;
    InitializeSRWLock(m);
    return 0;
}

static inline int pthread_mutex_destroy(pthread_mutex_t *m)
{
    (void)m;
    return 0;
}

static inline int pthread_mutex_lock(pthread_mutex_t *m)
{
    AcquireSRWLockExclusive(m);
    return 0;
}

static inline int pthread_mutex_trylock(pthread_mutex_t *m)
{
    return TryAcquireSRWLockExclusive(m) ? 0 : EBUSY;
}

static inline int pthread_mutex_unlock(pthread_mutex_t *m)
{
    ReleaseSRWLockExclusive(m);
    return 0;
}

static inline int pthread_condattr_init(pthread_condattr_t *a)
{
    if (a) {
        *a = 0;
    }
    return 0;
}

static inline int pthread_condattr_destroy(pthread_condattr_t *a)
{
    (void)a;
    return 0;
}

static inline int pthread_condattr_setclock(pthread_condattr_t *a, clockid_t clk)
{
    if (a) {
        *a = clk;
    }
    return 0;
}

static inline int pthread_cond_init(pthread_cond_t *c, const pthread_condattr_t *a)
{
    (void)a;
    InitializeConditionVariable(c);
    return 0;
}

static inline int pthread_cond_destroy(pthread_cond_t *c)
{
    (void)c;
    return 0;
}

static inline int pthread_cond_signal(pthread_cond_t *c)
{
    WakeConditionVariable(c);
    return 0;
}

static inline int pthread_cond_broadcast(pthread_cond_t *c)
{
    WakeAllConditionVariable(c);
    return 0;
}

static inline int pthread_cond_wait(pthread_cond_t *c, pthread_mutex_t *m)
{
    return SleepConditionVariableSRW(c, m, INFINITE, 0) ? 0 : EINVAL;
}

static inline int pthread_cond_timedwait(pthread_cond_t *c, pthread_mutex_t *m,
                                         const struct timespec *abstime)
{
    struct timespec now;
    clock_gettime(CLOCK_MONOTONIC, &now);
    int64_t diff_ns = ((int64_t)abstime->tv_sec - (int64_t)now.tv_sec) * 1000000000LL
        + ((int64_t)abstime->tv_nsec - (int64_t)now.tv_nsec);
    DWORD ms = diff_ns > 0 ? (DWORD)((diff_ns + 999999LL) / 1000000LL) : 0;
    if (SleepConditionVariableSRW(c, m, ms, 0)) {
        return 0;
    }
    return GetLastError() == ERROR_TIMEOUT ? ETIMEDOUT : EINVAL;
}

static BOOL CALLBACK xb_once_trampoline(PINIT_ONCE once, PVOID param, PVOID *ctx)
{
    (void)once;
    (void)ctx;
    void (*fn)(void) = (void (*)(void))param;
    fn();
    return TRUE;
}

static inline int pthread_once(pthread_once_t *once, void (*fn)(void))
{
    InitOnceExecuteOnce(once, xb_once_trampoline, (PVOID)fn, NULL);
    return 0;
}

static inline int pthread_attr_init(pthread_attr_t *a)
{
    if (a) {
        a->stack_size = 0;
    }
    return 0;
}

static inline int pthread_attr_destroy(pthread_attr_t *a)
{
    (void)a;
    return 0;
}

static inline int pthread_attr_setstacksize(pthread_attr_t *a, size_t sz)
{
    if (a) {
        a->stack_size = sz;
    }
    return 0;
}

static DWORD WINAPI xb_thread_trampoline(LPVOID p)
{
    xb_pthread_handle *t = (xb_pthread_handle *)p;
    void *ret = t->fn(t->arg);
    t->ret = ret;
    if (__atomic_load_n(&t->detached, __ATOMIC_ACQUIRE)) {
        CloseHandle(t->h);
        free(t);
    }
    return 0;
}

static inline int pthread_create(pthread_t *out, const pthread_attr_t *attr,
                                 void *(*fn)(void *), void *arg)
{
    xb_pthread_handle *t = (xb_pthread_handle *)calloc(1, sizeof(*t));
    if (!t) {
        return ENOMEM;
    }
    t->fn = fn;
    t->arg = arg;
    size_t stack = attr ? attr->stack_size : 0;
    t->h = CreateThread(NULL, stack, xb_thread_trampoline, t, 0, NULL);
    if (!t->h) {
        free(t);
        return EAGAIN;
    }
    *out = t;
    return 0;
}

static inline int pthread_join(pthread_t t, void **retval)
{
    if (!t) {
        return EINVAL;
    }
    WaitForSingleObject(t->h, INFINITE);
    if (retval) {
        *retval = t->ret;
    }
    CloseHandle(t->h);
    free(t);
    return 0;
}

static inline int pthread_detach(pthread_t t)
{
    if (!t) {
        return EINVAL;
    }
    if (WaitForSingleObject(t->h, 0) == WAIT_OBJECT_0) {
        CloseHandle(t->h);
        free(t);
    } else {
        __atomic_store_n(&t->detached, 1, __ATOMIC_RELEASE);
    }
    return 0;
}

static inline pthread_t pthread_self(void)
{
    return (pthread_t)(uintptr_t)GetCurrentThreadId();
}

static inline int pthread_equal(pthread_t a, pthread_t b)
{
    return a == b;
}

static inline int pthread_setname_np(pthread_t t, const char *name)
{
    (void)t;
    (void)name;
    return 0;
}

static inline int pthread_getcpuclockid(pthread_t t, clockid_t *clk)
{
    (void)t;
    (void)clk;
    return ENOSYS;
}

#endif
