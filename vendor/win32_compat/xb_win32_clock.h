#ifndef XB_WIN32_CLOCK_H
#define XB_WIN32_CLOCK_H

#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifdef far
#undef far
#endif
#ifdef near
#undef near
#endif
#include <errno.h>
#include <stdint.h>
#include <time.h>

typedef int clockid_t;

#ifndef CLOCK_REALTIME
#define CLOCK_REALTIME 0
#endif
#ifndef CLOCK_MONOTONIC
#define CLOCK_MONOTONIC 1
#endif
#ifndef CLOCK_THREAD_CPUTIME_ID
#define CLOCK_THREAD_CPUTIME_ID 3
#endif
#ifndef TIMER_ABSTIME
#define TIMER_ABSTIME 1
#endif

static inline uint64_t xb_win32_qpc_ns(void)
{
    static LARGE_INTEGER freq;
    if (freq.QuadPart == 0) {
        QueryPerformanceFrequency(&freq);
        if (freq.QuadPart <= 0) {
            freq.QuadPart = 1;
        }
    }
    LARGE_INTEGER c;
    QueryPerformanceCounter(&c);
    uint64_t ticks = c.QuadPart > 0 ? (uint64_t)c.QuadPart : 0;
    uint64_t f = (uint64_t)freq.QuadPart;
    return (ticks / f) * 1000000000ULL + ((ticks % f) * 1000000000ULL) / f;
}

static inline int clock_gettime(clockid_t clk_id, struct timespec *ts)
{
    if (!ts) {
        errno = EINVAL;
        return -1;
    }
    if (clk_id == CLOCK_MONOTONIC) {
        uint64_t ns = xb_win32_qpc_ns();
        ts->tv_sec = (time_t)(ns / 1000000000ULL);
        ts->tv_nsec = (long)(ns % 1000000000ULL);
        return 0;
    }
    if (clk_id == CLOCK_REALTIME) {
        FILETIME ft;
        GetSystemTimeAsFileTime(&ft);
        ULARGE_INTEGER ui;
        ui.LowPart = ft.dwLowDateTime;
        ui.HighPart = ft.dwHighDateTime;
        /* Windows epoch (1601) to Unix epoch (1970) in 100ns units */
        uint64_t unix_100ns = ui.QuadPart > 116444736000000000ULL
            ? (ui.QuadPart - 116444736000000000ULL) : 0;
        ts->tv_sec = (time_t)(unix_100ns / 10000000ULL);
        ts->tv_nsec = (long)((unix_100ns % 10000000ULL) * 100ULL);
        return 0;
    }
    if (clk_id == CLOCK_THREAD_CPUTIME_ID) {
        FILETIME cr, ex, kt, ut;
        if (GetThreadTimes(GetCurrentThread(), &cr, &ex, &kt, &ut)) {
            uint64_t k = ((uint64_t)kt.dwHighDateTime << 32) | kt.dwLowDateTime;
            uint64_t u = ((uint64_t)ut.dwHighDateTime << 32) | ut.dwLowDateTime;
            uint64_t ns = (k + u) * 100ULL;
            ts->tv_sec = (time_t)(ns / 1000000000ULL);
            ts->tv_nsec = (long)(ns % 1000000000ULL);
            return 0;
        }
    }
    ts->tv_sec = 0;
    ts->tv_nsec = 0;
    return -1;
}

static inline int nanosleep(const struct timespec *req, struct timespec *rem)
{
    (void)rem;
    if (!req) {
        return -1;
    }
    int64_t ms = (int64_t)req->tv_sec * 1000 + (req->tv_nsec + 999999) / 1000000;
    if (ms > 0) {
        Sleep((DWORD)ms);
    }
    return 0;
}

static inline int clock_nanosleep(clockid_t clk_id, int flags, const struct timespec *req,
                                  struct timespec *rem)
{
    (void)rem;
    if (!req) {
        return EINVAL;
    }
    if (flags & TIMER_ABSTIME) {
        struct timespec now;
        if (clock_gettime(clk_id, &now) != 0) {
            return EINVAL;
        }
        int64_t diff_ns = ((int64_t)req->tv_sec - (int64_t)now.tv_sec) * 1000000000LL
            + ((int64_t)req->tv_nsec - (int64_t)now.tv_nsec);
        if (diff_ns > 0) {
            DWORD ms = (DWORD)((diff_ns + 999999LL) / 1000000LL);
            Sleep(ms);
        }
        return 0;
    }
    return nanosleep(req, rem) == 0 ? 0 : EINVAL;
}

#endif
