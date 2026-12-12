#ifndef XB_WIN32_SCHED_H
#define XB_WIN32_SCHED_H

#include "xb_win32_clock.h"

static inline int sched_yield(void)
{
    SwitchToThread();
    return 0;
}

#endif
