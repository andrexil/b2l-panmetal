/*
 * SPDX-License-Identifier: MIT
 *
 * PanMetal: a direct Metal driver core for the Mali-G76 (Bifrost v7, Job Manager).
 * Design: docs/design.md.
 *
 * This library takes the place of libhakiosair (Mesa's Gallium panfrost behind the
 * air_metal.h contract). It exports the same rwa_* calls, so the Scion/B2L Objective-C
 * device layer (userspace/metal/scion/hakiosmetal_air.m) is reused unchanged, but under
 * them there is no Gallium: Metal objects become Mali descriptors and job chains, built
 * with panfrost's hardware-description code and compiled by Mesa's Bifrost compiler,
 * and submitted to the kernel's HakiosMali service through the panfrost-style calls
 * of userspace/mesa/hakios-drm.
 *
 * Milestone 0 (this file): the device opens the GPU service, names itself, and owns
 * buffers (CREATE_BO / map / GEM_CLOSE). Every other call answers "not yet" with a
 * sentence and logs its name once, so the first WindowServer run lists exactly what it
 * asks for, in order. The calls the device layer requires to load at all
 * (compute_create, dispatch, texture_create, sampler_create) exist as refusals.
 */
#include <errno.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/sysctl.h>

#include "xf86drm.h"                    /* userspace/mesa/hakios-drm: libdrm over IOKit */
#include "drm-uapi/panfrost_drm.h"      /* Mesa's include/ */
#include "air_metal.h"                  /* userspace/metal/scion: the contract */

#define PM_NAME "Mali-G76 MP12 (B2L PanMetal)"

/* ---------- logging: to the kernel log (kern.hakios.say) and stderr ---------- */

static void
pm_say(const char *format, ...)
{
	char line[240];
	va_list ap;
	va_start(ap, format);
	int n = vsnprintf(line, sizeof(line), format, ap);
	va_end(ap);
	if (n <= 0)
		return;
	(void)sysctlbyname("kern.hakios.say", NULL, NULL, line, strlen(line));
	fprintf(stderr, "%s\n", line);
}

static void
pm_why(char *why, size_t why_size, const char *format, ...)
{
	if (why == NULL || why_size == 0)
		return;
	va_list ap;
	va_start(ap, format);
	vsnprintf(why, why_size, format, ap);
	va_end(ap);
}

/* A refusal: one log line per call site, a sentence for the caller every time. */
#define PM_NOT_YET(why, why_size, what)                                                   \
	do {                                                                              \
		static bool pm_said_;                                                     \
		if (!pm_said_) {                                                          \
			pm_said_ = true;                                                  \
			pm_say("PanMetal: %s asked for, not implemented yet", what);      \
		}                                                                         \
		pm_why(why, why_size, "PanMetal: %s is not implemented yet", what);       \
	} while (0)

/* ---------- device ---------- */

struct rwa_device {
	int fd;                 /* hakios-drm connection to HakiosMali */
	uint64_t gpu_id;        /* DRM_PANFROST_PARAM_GPU_PROD_ID */
	uint64_t shader_present;
	char name[64];
};

static int
pm_param(int fd, uint32_t param, uint64_t *value)
{
	struct drm_panfrost_get_param p = { .param = param };
	if (drmIoctl(fd, DRM_IOCTL_PANFROST_GET_PARAM, &p) != 0)
		return -1;
	*value = p.value;
	return 0;
}

struct rwa_device *
rwa_device_open(char *why, size_t why_size)
{
	int fd = drmOpenWithType("panfrost", NULL, 0);
	if (fd < 0) {
		pm_why(why, why_size, "PanMetal: the HakiosMali service did not open");
		pm_say("PanMetal: no GPU service (drmOpenWithType panfrost failed)");
		return NULL;
	}
	struct rwa_device *d = calloc(1, sizeof(*d));
	if (d == NULL) {
		pm_why(why, why_size, "PanMetal: out of memory");
		return NULL;
	}
	d->fd = fd;
	(void)pm_param(fd, DRM_PANFROST_PARAM_GPU_PROD_ID, &d->gpu_id);
	(void)pm_param(fd, DRM_PANFROST_PARAM_SHADER_PRESENT, &d->shader_present);
	snprintf(d->name, sizeof(d->name), "%s", PM_NAME);
	pm_say("PanMetal: device open, GPU product 0x%llx, shader cores 0x%llx",
	       (unsigned long long)d->gpu_id, (unsigned long long)d->shader_present);
	return d;
}

void
rwa_device_close(struct rwa_device *device)
{
	if (device == NULL)
		return;
	/* the hakios-drm connection is per process and shared; it is not closed here */
	free(device);
}

const char *
rwa_device_name(struct rwa_device *device)
{
	return device != NULL ? device->name : PM_NAME;
}

/* ---------- buffers: GPU memory the CPU maps write-combined ---------- */

struct rwa_buffer {
	struct rwa_device *device;
	uint32_t handle;        /* GEM handle */
	uint64_t gpu_va;        /* where the GPU sees it (CREATE_BO's offset) */
	size_t size;
	void *cpu;
};

struct rwa_buffer *
rwa_buffer_create(struct rwa_device *device, size_t size, char *why, size_t why_size)
{
	if (device == NULL || size == 0) {
		pm_why(why, why_size, "PanMetal: a buffer of %zu bytes on no device", size);
		return NULL;
	}
	struct drm_panfrost_create_bo c = { .size = (uint32_t)size, .flags = 0 };
	if ((size_t)c.size != size) {
		pm_why(why, why_size, "PanMetal: a %zu-byte buffer is larger than 4 GiB", size);
		return NULL;
	}
	if (drmIoctl(device->fd, DRM_IOCTL_PANFROST_CREATE_BO, &c) != 0) {
		pm_why(why, why_size, "PanMetal: CREATE_BO of %zu bytes failed (errno %d)", size, errno);
		return NULL;
	}
	struct rwa_buffer *b = calloc(1, sizeof(*b));
	if (b == NULL) {
		drmCloseBufferHandle(device->fd, c.handle);
		pm_why(why, why_size, "PanMetal: out of memory");
		return NULL;
	}
	b->device = device;
	b->handle = c.handle;
	b->gpu_va = c.offset;
	b->size = size;
	b->cpu = hakios_drm_map(device->fd, c.handle, size);
	if (b->cpu == (void *)-1) {
		drmCloseBufferHandle(device->fd, c.handle);
		free(b);
		pm_why(why, why_size, "PanMetal: mapping a %zu-byte buffer failed", size);
		return NULL;
	}
	return b;
}

void *
rwa_buffer_map(struct rwa_buffer *buffer)
{
	return buffer != NULL ? buffer->cpu : NULL;
}

size_t
rwa_buffer_size(struct rwa_buffer *buffer)
{
	return buffer != NULL ? buffer->size : 0;
}

void
rwa_buffer_destroy(struct rwa_buffer *buffer)
{
	if (buffer == NULL)
		return;
	hakios_drm_unmap(buffer->device->fd, buffer->handle, buffer->cpu);
	drmCloseBufferHandle(buffer->device->fd, buffer->handle);
	free(buffer);
}

/* ---------- not yet: the calls the device layer requires in order to load ---------- */

struct rwa_compute *
rwa_compute_create(struct rwa_device *device, const void *bitcode, size_t size,
		   const char *entry, struct rwa_compute_info *info, char *why, size_t why_size)
{
	(void)device; (void)bitcode; (void)size; (void)info;
	PM_NOT_YET(why, why_size, "a compute pipeline");
	pm_say("PanMetal: compute entry %s (%zu bytes of AIR)", entry ? entry : "?", size);
	return NULL;
}

void
rwa_compute_destroy(struct rwa_compute *compute)
{
	(void)compute;
}

int
rwa_dispatch(struct rwa_compute *compute, const struct rwa_bindings *bindings,
	     const unsigned groups[3], const unsigned group_size[3], char *why, size_t why_size)
{
	(void)compute; (void)bindings; (void)groups; (void)group_size;
	PM_NOT_YET(why, why_size, "a compute dispatch");
	return -1;
}

struct rwa_texture *
rwa_texture_create(struct rwa_device *device, const struct rwa_texture_shape *shape,
		   char *why, size_t why_size)
{
	(void)device; (void)shape;
	PM_NOT_YET(why, why_size, "a texture");
	return NULL;
}

void
rwa_texture_destroy(struct rwa_texture *texture)
{
	(void)texture;
}

struct rwa_sampler *
rwa_sampler_create(struct rwa_device *device, const struct rwa_sampler_state *state,
		   char *why, size_t why_size)
{
	(void)device; (void)state;
	PM_NOT_YET(why, why_size, "a sampler");
	return NULL;
}

void
rwa_sampler_destroy(struct rwa_sampler *sampler)
{
	(void)sampler;
}

int
rwa_finish(struct rwa_device *device, char *why, size_t why_size)
{
	(void)device; (void)why; (void)why_size;
	return 0;       /* nothing is ever submitted yet, so everything is finished */
}
