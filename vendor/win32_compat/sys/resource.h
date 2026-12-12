#ifndef XB_WIN32_SYS_RESOURCE_H
#define XB_WIN32_SYS_RESOURCE_H

#define PRIO_PROCESS 0

static inline int setpriority(int which, unsigned int who, int prio)
{
    (void)which;
    (void)who;
    (void)prio;
    return 0;
}

#endif
