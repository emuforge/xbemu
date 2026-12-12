#ifndef XB_WIN32_UNISTD_H
#define XB_WIN32_UNISTD_H

#include "xb_win32_clock.h"
#include <io.h>
#include <malloc.h>
#include <process.h>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/stat.h>

#ifndef S_ISDIR
#define S_ISDIR(m) (((m) & _S_IFMT) == _S_IFDIR)
#endif
#ifndef S_ISREG
#define S_ISREG(m) (((m) & _S_IFMT) == _S_IFREG)
#endif
#ifndef strtok_r
#define strtok_r strtok_s
#endif

static inline int posix_memalign(void **memptr, size_t alignment, size_t size)
{
    if (!memptr || alignment == 0 || (alignment & (alignment - 1)) != 0) {
        return EINVAL;
    }
    void *p = _aligned_malloc(size ? size : alignment, alignment);
    if (!p) {
        return ENOMEM;
    }
    *memptr = p;
    return 0;
}

static inline void nc_win_thread_priority(int prio)
{
    SetThreadPriority(GetCurrentThread(), prio);
}

#ifndef _SSIZE_T_DEFINED
#define _SSIZE_T_DEFINED
typedef ptrdiff_t ssize_t;
#endif
typedef unsigned int useconds_t;

#ifndef F_OK
#define F_OK 0
#define W_OK 2
#define R_OK 4
#endif

#ifndef _SC_PAGESIZE
#define _SC_PAGESIZE 1
#endif
#ifndef _SC_NPROCESSORS_ONLN
#define _SC_NPROCESSORS_ONLN 2
#endif

static inline int usleep(useconds_t usec)
{
    if (usec < 1000) {
        SwitchToThread();
        return 0;
    }
    Sleep((DWORD)(usec / 1000));
    return 0;
}

static inline unsigned int sleep(unsigned int sec)
{
    Sleep(sec * 1000);
    return 0;
}

static inline long sysconf(int name)
{
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    if (name == _SC_PAGESIZE) {
        return (long)si.dwPageSize;
    }
    if (name == _SC_NPROCESSORS_ONLN) {
        return (long)si.dwNumberOfProcessors;
    }
    return -1;
}

static inline int fsync(int fd)
{
    return _commit(fd);
}

#endif
