#pragma once
#include <stdlib.h>
#ifdef _WIN32
#include <malloc.h>
#endif

// Pair these functions: Windows aligned blocks cannot be released with free().
static inline void *lr_aligned_alloc(size_t alignment, size_t size) {
    if (size == 0) size = alignment;
    void *block = NULL;
#ifdef _WIN32
    block = _aligned_malloc(size, alignment);
#else
    if (posix_memalign(&block, alignment, size) != 0) block = NULL;
#endif
    if (!block) abort();
    return block;
}

static inline void lr_aligned_free(void *block) {
#ifdef _WIN32
    _aligned_free(block);
#else
    free(block);
#endif
}
