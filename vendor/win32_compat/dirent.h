#ifndef XB_WIN32_DIRENT_H
#define XB_WIN32_DIRENT_H

#include "xb_win32_clock.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct dirent {
    char d_name[MAX_PATH];
};

typedef struct DIR {
    HANDLE handle;
    WIN32_FIND_DATAA data;
    int first;
    struct dirent ent;
} DIR;

static inline DIR *opendir(const char *path)
{
    if (!path || !path[0]) {
        return NULL;
    }
    char pattern[MAX_PATH];
    snprintf(pattern, sizeof(pattern), "%s\\*", path);
    DIR *d = (DIR *)calloc(1, sizeof(*d));
    if (!d) {
        return NULL;
    }
    d->handle = FindFirstFileA(pattern, &d->data);
    if (d->handle == INVALID_HANDLE_VALUE) {
        free(d);
        return NULL;
    }
    d->first = 1;
    return d;
}

static inline struct dirent *readdir(DIR *d)
{
    if (!d) {
        return NULL;
    }
    if (d->first) {
        d->first = 0;
    } else if (!FindNextFileA(d->handle, &d->data)) {
        return NULL;
    }
    strncpy(d->ent.d_name, d->data.cFileName, sizeof(d->ent.d_name) - 1);
    d->ent.d_name[sizeof(d->ent.d_name) - 1] = '\0';
    return &d->ent;
}

static inline int closedir(DIR *d)
{
    if (!d) {
        return -1;
    }
    FindClose(d->handle);
    free(d);
    return 0;
}

#endif
