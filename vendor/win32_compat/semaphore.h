#ifndef XB_WIN32_SEMAPHORE_H
#define XB_WIN32_SEMAPHORE_H

#include "xb_win32_clock.h"
#include <limits.h>

typedef struct sem_t {
    HANDLE h;
} sem_t;

static inline int sem_init(sem_t *s, int pshared, unsigned int value)
{
    (void)pshared;
    s->h = CreateSemaphoreA(NULL, (LONG)value, LONG_MAX, NULL);
    return s->h ? 0 : -1;
}

static inline int sem_destroy(sem_t *s)
{
    if (s->h) {
        CloseHandle(s->h);
        s->h = NULL;
    }
    return 0;
}

static inline int sem_post(sem_t *s)
{
    return ReleaseSemaphore(s->h, 1, NULL) ? 0 : -1;
}

static inline int sem_wait(sem_t *s)
{
    return WaitForSingleObject(s->h, INFINITE) == WAIT_OBJECT_0 ? 0 : -1;
}

static inline int sem_trywait(sem_t *s)
{
    if (WaitForSingleObject(s->h, 0) == WAIT_OBJECT_0) {
        return 0;
    }
    errno = EAGAIN;
    return -1;
}

static inline int sem_timedwait(sem_t *s, const struct timespec *abstime)
{
    struct timespec now;
    clock_gettime(CLOCK_REALTIME, &now);
    int64_t diff_ns = ((int64_t)abstime->tv_sec - (int64_t)now.tv_sec) * 1000000000LL
        + ((int64_t)abstime->tv_nsec - (int64_t)now.tv_nsec);
    DWORD ms = diff_ns > 0 ? (DWORD)((diff_ns + 999999LL) / 1000000LL) : 0;
    DWORD r = WaitForSingleObject(s->h, ms);
    if (r == WAIT_OBJECT_0) {
        return 0;
    }
    errno = (r == WAIT_TIMEOUT) ? ETIMEDOUT : EINVAL;
    return -1;
}

#endif
