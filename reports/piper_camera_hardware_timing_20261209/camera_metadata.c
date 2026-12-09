/* Minimal nonblocking reader for the metadata sibling of an existing V4L2 stream.
 * Linux UAPI structures are compiled for the running host. No pixel FD is opened here. */
#include <errno.h>
#include <fcntl.h>
#include <linux/videodev2.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#define NBUFS 8
struct reader {
    int fd;
    unsigned count;
    int streaming;
    struct { void *ptr; size_t length; } maps[NBUFS];
};

static int request(int fd, unsigned long op, void *arg) {
    int rc;
    do { rc = ioctl(fd, op, arg); } while (rc < 0 && errno == EINTR);
    return rc;
}

void meta_close(struct reader *r) {
    if (!r) return;
    if (r->fd >= 0) {
        enum v4l2_buf_type type = V4L2_BUF_TYPE_META_CAPTURE;
        if (r->streaming) request(r->fd, VIDIOC_STREAMOFF, &type);
        for (unsigned i = 0; i < r->count; i++)
            if (r->maps[i].ptr && r->maps[i].ptr != MAP_FAILED)
                munmap(r->maps[i].ptr, r->maps[i].length);
        close(r->fd);
    }
    free(r);
}

struct reader *meta_open(const char *node, uint32_t *actual_fourcc) {
    struct reader *r = calloc(1, sizeof(*r));
    if (!r) return NULL;
    r->fd = open(node, O_RDWR | O_NONBLOCK | O_CLOEXEC);
    if (r->fd < 0) goto fail;
    struct v4l2_format fmt = {.type=V4L2_BUF_TYPE_META_CAPTURE};
    fmt.fmt.meta.dataformat = v4l2_fourcc('D','4','X','X');
    if (request(r->fd, VIDIOC_S_FMT, &fmt) < 0) goto fail;
    *actual_fourcc = fmt.fmt.meta.dataformat;
    if (*actual_fourcc != v4l2_fourcc('D','4','X','X') && *actual_fourcc != V4L2_META_FMT_UVC) {
        errno = ENOTSUP;
        goto fail;
    }
    struct v4l2_requestbuffers req = {.count=NBUFS, .type=fmt.type, .memory=V4L2_MEMORY_MMAP};
    if (request(r->fd, VIDIOC_REQBUFS, &req) < 0) goto fail;
    if (!req.count || req.count>NBUFS) { errno=ENOBUFS; goto fail; }
    r->count=req.count;
    for (unsigned i=0; i<req.count; i++) {
        struct v4l2_buffer b = {.index=i, .type=fmt.type, .memory=V4L2_MEMORY_MMAP};
        if (request(r->fd, VIDIOC_QUERYBUF, &b) < 0) goto fail;
        r->maps[i].length = b.length;
        r->maps[i].ptr = mmap(NULL, b.length, PROT_READ|PROT_WRITE, MAP_SHARED, r->fd, b.m.offset);
        if (r->maps[i].ptr == MAP_FAILED || request(r->fd, VIDIOC_QBUF, &b) < 0) goto fail;
    }
    if (request(r->fd, VIDIOC_STREAMON, &fmt.type) < 0) goto fail;
    r->streaming = 1;
    return r;
fail: {
    int err = errno;
    meta_close(r);
    errno = err;
    return NULL;
}
}

/* Returns payload length, -EAGAIN, or a negative errno. */
int meta_next(struct reader *r, uint64_t *timestamp_us, uint32_t *sequence,
              uint32_t *flags, unsigned char *out, size_t capacity) {
    struct v4l2_buffer b = {.type=V4L2_BUF_TYPE_META_CAPTURE, .memory=V4L2_MEMORY_MMAP};
    if (request(r->fd, VIDIOC_DQBUF, &b) < 0) return -errno;
    int rc = -EPROTO;
    if (b.index < r->count && b.bytesused <= r->maps[b.index].length && b.bytesused <= capacity) {
        *timestamp_us = (uint64_t)b.timestamp.tv_sec * 1000000 + b.timestamp.tv_usec;
        *sequence = b.sequence;
        *flags = b.flags;
        memcpy(out, r->maps[b.index].ptr, b.bytesused);
        rc = (int)b.bytesused;
    }
    if (request(r->fd, VIDIOC_QBUF, &b) < 0) return -errno;
    return rc;
}
