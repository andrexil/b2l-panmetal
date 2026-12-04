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
 * Milestone 0: the device opens the GPU service, names itself, and owns buffers
 * (CREATE_BO / map / GEM_CLOSE). Milestone 1: textures in GPU memory (linear, every
 * level and layer in one buffer object), textures over IOSurfaces (the kernel hands the
 * surface's memory over), CPU reads and writes of them, and samplers. Every other call
 * answers "not yet" with a sentence and logs its name once, so each WindowServer run
 * lists exactly what it asks for next.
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

/* ---------- textures (milestone 1): GPU memory, linear layout ----------
 *
 * A texture is one buffer object holding every mip level of every array layer, each level's rows aligned to 64 bytes
 * (the Mali's linear-texture row alignment), levels one after the other inside a layer, layers one after the other.
 * The GPU will read and write them in place from milestone 2; until then the CPU fills and reads them through the
 * write-combined mapping. A texture over an IOSurface is the surface's own memory, handed over by the kernel
 * (HakiosMali request 0x7e) with the surface's row length; it has one level and one layer.
 */

/* bytes per pixel of a Metal pixel format (MTLPixelFormat values); 0 for one this driver does not lay out */
static unsigned
pm_format_bytes(unsigned format)
{
	switch (format) {
	case 1:                                         /* A8Unorm */
	case 10: case 11: case 12: case 13: case 14:    /* R8 Unorm/sRGB/Snorm/Uint/Sint */
	case 253:                                       /* Stencil8 */
		return 1;
	case 20: case 22: case 23: case 24: case 25:    /* R16 Unorm/Snorm/Uint/Sint/Float */
	case 30: case 31: case 32: case 33: case 34:    /* RG8 Unorm/sRGB/Snorm/Uint/Sint */
	case 40: case 41: case 42: case 43:             /* B5G6R5, A1BGR5, ABGR4, BGR5A1 */
		return 2;
	case 53: case 54: case 55:                      /* R32 Uint/Sint/Float */
	case 60: case 62: case 63: case 64: case 65:    /* RG16 Unorm/Snorm/Uint/Sint/Float */
	case 70: case 71: case 72: case 73: case 74:    /* RGBA8 Unorm/sRGB/Snorm/Uint/Sint */
	case 80: case 81:                               /* BGRA8 Unorm/sRGB */
	case 90: case 91: case 92: case 93: case 94:    /* RGB10A2 Unorm/Uint, RG11B10F, RGB9E5, BGR10A2 */
	case 252:                                       /* Depth32Float */
	case 554: case 555:                             /* BGR10_XR, BGR10_XR_sRGB */
		return 4;
	case 103: case 104: case 105:                   /* RG32 Uint/Sint/Float */
	case 110: case 112: case 113: case 114: case 115: /* RGBA16 Unorm/Snorm/Uint/Sint/Float */
	case 260:                                       /* Depth32Float_Stencil8 */
	case 552: case 553:                             /* BGRA10_XR, BGRA10_XR_sRGB */
		return 8;
	case 123: case 124: case 125:                   /* RGBA32 Uint/Sint/Float */
		return 16;
	default:
		return 0;
	}
}

#define PM_MAX_LEVELS 16

struct rwa_texture {
	struct rwa_device *device;
	struct rwa_texture_shape shape;
	unsigned bpp;
	uint32_t handle;                        /* GEM handle of the memory */
	uint64_t gpu_va;
	uint8_t *cpu;
	size_t size;                            /* bytes mapped */
	bool surface;                           /* the memory is an IOSurface's (not freed here) */
	unsigned row_bytes[PM_MAX_LEVELS];
	size_t level_offset[PM_MAX_LEVELS];     /* inside one layer */
	size_t layer_bytes;
	size_t base;                            /* where pixels start (an IOSurface's offset) */
};

static unsigned
pm_level_dim(unsigned base, unsigned level)
{
	unsigned d = base >> level;
	return d != 0 ? d : 1;
}

static uint64_t
pm_bo_va(int fd, uint32_t handle)
{
	struct drm_panfrost_get_bo_offset q = { .handle = handle };
	if (drmIoctl(fd, DRM_IOCTL_PANFROST_GET_BO_OFFSET, &q) != 0)
		return 0;
	return q.offset;
}

static bool
pm_texture_layout(struct rwa_texture *t, char *why, size_t why_size)
{
	const struct rwa_texture_shape *s = &t->shape;
	unsigned levels = s->mip_levels ? s->mip_levels : 1;
	if (levels > PM_MAX_LEVELS) {
		pm_why(why, why_size, "PanMetal: %u mip levels (at most %u)", levels, PM_MAX_LEVELS);
		return false;
	}
	size_t offset = 0;
	unsigned samples = s->sample_count ? s->sample_count : 1;
	for (unsigned l = 0; l < levels; l++) {
		unsigned w = pm_level_dim(s->width, l), h = pm_level_dim(s->height, l);
		unsigned d = pm_level_dim(s->depth ? s->depth : 1, l);
		t->row_bytes[l] = (unsigned)(((size_t)w * t->bpp * samples + 63) & ~(size_t)63);
		t->level_offset[l] = offset;
		offset += (size_t)t->row_bytes[l] * h * d;
		offset = (offset + 63) & ~(size_t)63;
	}
	t->layer_bytes = offset;
	return true;
}

struct rwa_texture *
rwa_texture_create(struct rwa_device *device, const struct rwa_texture_shape *shape,
		   char *why, size_t why_size)
{
	if (device == NULL || shape == NULL || shape->width == 0 || shape->height == 0) {
		pm_why(why, why_size, "PanMetal: a texture with no size");
		return NULL;
	}
	unsigned bpp = pm_format_bytes(shape->pixel_format);
	if (bpp == 0) {
		pm_say("PanMetal: texture format %u not laid out yet (%ux%u)", shape->pixel_format,
		       shape->width, shape->height);
		pm_why(why, why_size, "PanMetal: Metal pixel format %u is not supported yet", shape->pixel_format);
		return NULL;
	}
	struct rwa_texture *t = calloc(1, sizeof(*t));
	if (t == NULL) {
		pm_why(why, why_size, "PanMetal: out of memory");
		return NULL;
	}
	t->device = device;
	t->shape = *shape;
	t->bpp = bpp;
	if (!pm_texture_layout(t, why, why_size)) {
		free(t);
		return NULL;
	}
	unsigned layers = shape->array_length ? shape->array_length : 1;
	if (shape->type == 5 || shape->type == 6)       /* MTLTextureTypeCube, CubeArray: six faces a layer */
		layers *= 6;
	size_t size = t->layer_bytes * layers;
	struct drm_panfrost_create_bo c = { .size = (uint32_t)size, .flags = 0 };
	if ((size_t)c.size != size || drmIoctl(device->fd, DRM_IOCTL_PANFROST_CREATE_BO, &c) != 0) {
		pm_why(why, why_size, "PanMetal: no GPU memory for a %ux%u texture (%zu bytes, errno %d)",
		       shape->width, shape->height, size, errno);
		free(t);
		return NULL;
	}
	t->handle = c.handle;
	t->gpu_va = c.offset;
	t->size = size;
	t->cpu = hakios_drm_map(device->fd, c.handle, size);
	if (t->cpu == (void *)-1) {
		drmCloseBufferHandle(device->fd, c.handle);
		free(t);
		pm_why(why, why_size, "PanMetal: mapping a %zu-byte texture failed", size);
		return NULL;
	}
	memset(t->cpu, 0, size);
	static unsigned said;
	if (said++ < 16)
		pm_say("PanMetal: texture %ux%u format %u levels %u layers %u: %zu bytes at GPU 0x%llx",
		       shape->width, shape->height, shape->pixel_format, shape->mip_levels, layers, size,
		       (unsigned long long)t->gpu_va);
	return t;
}

struct rwa_texture *
rwa_texture_from_surface(struct rwa_device *device, const struct rwa_texture_shape *shape, int surface_id,
			 unsigned offset, unsigned row_bytes, char *why, size_t why_size)
{
	if (device == NULL || shape == NULL) {
		pm_why(why, why_size, "PanMetal: a surface texture with no device or shape");
		return NULL;
	}
	unsigned bpp = pm_format_bytes(shape->pixel_format);
	if (bpp == 0 || row_bytes < shape->width * bpp) {
		pm_why(why, why_size, "PanMetal: surface %d: format %u, %u bytes a row for %u pixels", surface_id,
		       shape->pixel_format, row_bytes, shape->width);
		return NULL;
	}
	struct hakios_drm_surface d = { .surface = (uint32_t)surface_id };
	if (hakios_drm_surface(device->fd, &d) != 0) {
		pm_why(why, why_size, "PanMetal: the kernel does not know surface %d (errno %d)", surface_id, errno);
		return NULL;
	}
	uint32_t handle = 0;
	if (drmPrimeFDToHandle(device->fd, surface_id, &handle) != 0) {
		pm_why(why, why_size, "PanMetal: surface %d was not handed over (errno %d)", surface_id, errno);
		return NULL;
	}
	struct rwa_texture *t = calloc(1, sizeof(*t));
	if (t == NULL) {
		drmCloseBufferHandle(device->fd, handle);
		pm_why(why, why_size, "PanMetal: out of memory");
		return NULL;
	}
	t->device = device;
	t->shape = *shape;
	t->shape.mip_levels = 1;
	t->shape.array_length = 1;
	t->bpp = bpp;
	t->handle = handle;
	t->surface = true;
	t->size = (size_t)d.size;
	t->base = offset;
	t->row_bytes[0] = row_bytes;
	t->level_offset[0] = 0;
	t->layer_bytes = (size_t)row_bytes * shape->height;
	if (t->base + t->layer_bytes > t->size) {
		pm_why(why, why_size, "PanMetal: surface %d is %llu bytes, the texture needs %zu from %u", surface_id,
		       (unsigned long long)d.size, t->layer_bytes, offset);
		drmCloseBufferHandle(device->fd, handle);
		free(t);
		return NULL;
	}
	t->cpu = hakios_drm_map(device->fd, handle, t->size);
	if (t->cpu == (void *)-1) {
		drmCloseBufferHandle(device->fd, handle);
		free(t);
		pm_why(why, why_size, "PanMetal: mapping surface %d failed", surface_id);
		return NULL;
	}
	t->gpu_va = pm_bo_va(device->fd, handle);
	static unsigned said;
	if (said++ < 16)
		pm_say("PanMetal: surface %d as texture %ux%u format %u, %u bytes a row, GPU 0x%llx", surface_id,
		       shape->width, shape->height, shape->pixel_format, row_bytes, (unsigned long long)t->gpu_va);
	return t;
}

void
rwa_texture_destroy(struct rwa_texture *texture)
{
	if (texture == NULL)
		return;
	hakios_drm_unmap(texture->device->fd, texture->handle, texture->cpu);
	drmCloseBufferHandle(texture->device->fd, texture->handle);
	free(texture);
}

/* the bytes of (level, layer, origin): NULL when the box is outside the texture */
static uint8_t *
pm_texel(struct rwa_texture *t, unsigned level, unsigned layer, const unsigned origin[3], const unsigned size[3],
	 char *why, size_t why_size)
{
	const struct rwa_texture_shape *s = &t->shape;
	unsigned levels = s->mip_levels ? s->mip_levels : 1;
	unsigned layers = s->array_length ? s->array_length : 1;
	if (s->type == 5 || s->type == 6)
		layers *= 6;
	if (level >= levels || layer >= layers) {
		pm_why(why, why_size, "PanMetal: level %u layer %u of a texture with %u and %u", level, layer, levels, layers);
		return NULL;
	}
	unsigned w = pm_level_dim(s->width, level), h = pm_level_dim(s->height, level);
	unsigned d = pm_level_dim(s->depth ? s->depth : 1, level);
	if (origin[0] + size[0] > w || origin[1] + size[1] > h || origin[2] + (size[2] ? size[2] : 1) > d) {
		pm_why(why, why_size, "PanMetal: box %u,%u,%u + %ux%ux%u outside a %ux%ux%u level", origin[0], origin[1],
		       origin[2], size[0], size[1], size[2], w, h, d);
		return NULL;
	}
	size_t slice = (size_t)t->row_bytes[level] * h;
	return t->cpu + t->base + (size_t)layer * t->layer_bytes + t->level_offset[level] + slice * origin[2] +
	       (size_t)t->row_bytes[level] * origin[1] + (size_t)origin[0] * t->bpp;
}

static int
pm_texture_copy_rows(struct rwa_texture *t, unsigned level, unsigned layer, const unsigned origin[3],
		     const unsigned size[3], uint8_t *bytes, size_t stride, bool to_texture, char *why, size_t why_size)
{
	if (t == NULL || bytes == NULL) {
		pm_why(why, why_size, "PanMetal: no texture or no bytes");
		return -1;
	}
	uint8_t *at = pm_texel(t, level, layer, origin, size, why, why_size);
	if (at == NULL)
		return -1;
	size_t row = (size_t)size[0] * t->bpp;
	unsigned h = pm_level_dim(t->shape.height, level);
	unsigned depth = size[2] ? size[2] : 1;
	size_t slice = (size_t)t->row_bytes[level] * h;
	for (unsigned z = 0; z < depth; z++) {
		for (unsigned y = 0; y < size[1]; y++) {
			uint8_t *tex = at + slice * z + (size_t)t->row_bytes[level] * y;
			uint8_t *mem = bytes + (size_t)z * stride * size[1] + (size_t)y * stride;
			if (to_texture)
				memcpy(tex, mem, row);
			else
				memcpy(mem, tex, row);
		}
	}
	return 0;
}

int
rwa_texture_write(struct rwa_texture *texture, unsigned level, unsigned layer, const unsigned origin[3],
		  const unsigned size[3], const void *bytes, size_t stride, char *why, size_t why_size)
{
	return pm_texture_copy_rows(texture, level, layer, origin, size, (uint8_t *)(uintptr_t)bytes, stride, true,
				    why, why_size);
}

int
rwa_texture_read(struct rwa_texture *texture, unsigned level, unsigned layer, const unsigned origin[3],
		 const unsigned size[3], void *bytes, size_t stride, char *why, size_t why_size)
{
	return pm_texture_copy_rows(texture, level, layer, origin, size, bytes, stride, false, why, why_size);
}

/* ---------- samplers: the Metal state, turned into a Mali sampler descriptor at draw time (milestone 2) ---------- */

struct rwa_sampler {
	struct rwa_device *device;
	struct rwa_sampler_state state;
};

struct rwa_sampler *
rwa_sampler_create(struct rwa_device *device, const struct rwa_sampler_state *state,
		   char *why, size_t why_size)
{
	if (device == NULL || state == NULL) {
		pm_why(why, why_size, "PanMetal: a sampler with no device or state");
		return NULL;
	}
	struct rwa_sampler *s = calloc(1, sizeof(*s));
	if (s == NULL) {
		pm_why(why, why_size, "PanMetal: out of memory");
		return NULL;
	}
	s->device = device;
	s->state = *state;
	return s;
}

void
rwa_sampler_destroy(struct rwa_sampler *sampler)
{
	free(sampler);
}

int
rwa_finish(struct rwa_device *device, char *why, size_t why_size)
{
	(void)device; (void)why; (void)why_size;
	return 0;       /* nothing is ever submitted yet, so everything is finished */
}
