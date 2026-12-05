/* SPDX-License-Identifier: BSD-2-Clause
 * macOS Metal plug-in for the B2L macOS port (docs/design.md). The kernel publishes an IOAccelerator
 * (B2LMetalAccel.cpp, k38) with MetalPluginName B2LPanMetal and MetalPluginClassName B2LPanMetalDevice; macOS Metal
 * (_getMetalPluginClassForService) loads /System/Library/Extensions/B2LPanMetal.bundle and sends this class
 * -initWithAcceleratorPort:.
 *
 * B2LPanMetalDevice is the Scion/B2L Objective-C device (HakiosMetalDevice, libhakiosmetal) over the PanMetal core
 * (libpanmetal: the rwa_* contract with no Gallium under it). It is shown to WindowServer only, unless the boot-arg
 * b2l_panmetal_all=1 is set: WindowServer is the one process that cannot start without a Metal device
 * (SkyLight's WSSystemCanCompositeWithMetal aborts), and the first thing to make work. Log prefix "b2l-panmetal:".
 *
 * macOS-only part of the device (run 39: macOS Metal sends -_setAcceleratorService: right after
 * -initWithAcceleratorPort:, a method of MTLIOAccelDevice, the macOS base class of Apple's GPU drivers, which the
 * iOS-born device layer does not have). Below are that call and the macOS GPU-description properties of MTLDevice /
 * MTLDeviceSPI that GPU selection, SkyLight and CoreDisplay read (macOS 26.5 Metal, class-dump): a built-in,
 * low-power, non-removable GPU, alone in its peer group, the system default device. Feature queries the driver
 * cannot back yet answer NO. Each answer is logged once.
 */
#import <Foundation/Foundation.h>
#import <objc/runtime.h>
#include <dlfcn.h>
#include <dispatch/dispatch.h>
#include <IOKit/IOKitLib.h>
#include <stdarg.h>
#include <stdbool.h>
#include <stdio.h>
#include <string.h>
#include <sys/sysctl.h>
#include <unistd.h>

@interface HakiosMetalDevice : NSObject
- (instancetype)initWithAcceleratorPort:(io_service_t)port;
@end

@interface B2LPanMetalDevice : HakiosMetalDevice {
	id _b2lAcceleratorService;
}
@end

static void
psay(const char *format, ...)
{
	char line[400], out[440];
	va_list ap;
	va_start(ap, format);
	vsnprintf(line, sizeof(line), format, ap);
	va_end(ap);
	snprintf(out, sizeof(out), "b2l-panmetal: %s", line);
	(void)sysctlbyname("kern.hakios.say", NULL, NULL, out, strlen(out));
}

/* one line the first time a selector is asked, so the log names what macOS reads */
#define PM_ONCE(what)                                                    \
	do {                                                             \
		static bool said_;                                       \
		if (!said_) {                                            \
			said_ = true;                                    \
			psay("asked %s", what);                          \
		}                                                        \
	} while (0)

#define PM_BOOL(sel, value)                                              \
	- (BOOL)sel                                                      \
	{                                                                \
		PM_ONCE(#sel);                                           \
		return value;                                            \
	}

#define PM_U64(sel, value)                                               \
	- (unsigned long long)sel                                        \
	{                                                                \
		PM_ONCE(#sel);                                           \
		return value;                                            \
	}

#define PM_U32(sel, value)                                               \
	- (unsigned int)sel                                              \
	{                                                                \
		PM_ONCE(#sel);                                           \
		return value;                                            \
	}

/*
 * Software compositing until this driver can draw (run 52: WindowServer composited with CompositorMetal on this
 * device, which draws nothing, so every frame was black). SkyLight 25F71 (notes in the Hackintosh project, PLAN.md):
 *   - SLCADisplay::accelerator() is [MTLCopyAllDevices().firstObject acceleratorPort]; 0 gives the display SkyLight's
 *     CPU compositor (compositor_sw, CoreGraphics blits into the display's BGRA IOSurface): -acceleratorPort below.
 *   - Server-wide: WSCompositorSetDebugOptions(0x800000fe) = activate_compositor_sw(1), the handler of the supported
 *     debug option. It is not exported; its address comes from the exported SLSSetDebugOptions plus the 25F71 distance,
 *     and only after its first instructions match. Called twice after start-up, because WSCompositorActivateDefault
 *     (WSInitialize, CGXInitializeGL, CA accelerated-compositing init) re-applies Metal.
 * Boot-arg b2l_ws_sw=0 turns both off.
 */
static bool b2l_ws_sw_on(void)
{
	char args[1024] = "";
	size_t len = sizeof(args) - 1;
	(void)sysctlbyname("kern.bootargs", args, &len, NULL, 0);
	return strstr(args, "b2l_ws_sw=0") == NULL;
}

#define B2L_SKY_SLSSetDebugOptions          0x186d4b1a0ULL   /* SkyLight 25F71, unslid */
#define B2L_SKY_WSCompositorSetDebugOptions 0x186e7c8f4ULL

static void b2l_ws_force_software(const char *when)
{
	void *exported = dlsym(RTLD_DEFAULT, "SLSSetDebugOptions");
	if (exported == NULL) {
		psay("software compositor (%s): SLSSetDebugOptions not found", when);
		return;
	}
	uintptr_t base = (uintptr_t)exported & 0xfffffffffULL;   /* no pointer authentication on this CPU: strip */
	uintptr_t target = base - (uintptr_t)B2L_SKY_SLSSetDebugOptions + (uintptr_t)B2L_SKY_WSCompositorSetDebugOptions;
	const uint32_t *code = (const uint32_t *)target, *exp = (const uint32_t *)base;
	/* pacibsp; sub sp, sp, #0x60 / ...; mov x19, x0 at +0x18 (WSCompositorSetDebugOptions in 25F71) */
	if (exp[0] != 0xd503237fu || code[0] != 0xd503237fu || code[1] != 0xd10183ffu || code[6] != 0xaa0003f3u) {
		psay("software compositor (%s): SkyLight is not 25F71 (%08x %08x %08x %08x), left alone", when,
		    exp[0], code[0], code[1], code[6]);
		return;
	}
	((void (*)(uint32_t))target)(0x800000feu);
	psay("software compositor (%s): WSCompositorSetDebugOptions(0x800000fe) called", when);
}

@implementation B2LPanMetalDevice
/* 0: SkyLight gives each display its software compositor (see above) */
- (unsigned int)acceleratorPort
{
	static int on = -1;
	if (on < 0)
		on = b2l_ws_sw_on();
	PM_ONCE(on ? "acceleratorPort (answered 0: software compositor)" : "acceleratorPort");
	if (on || ![HakiosMetalDevice instancesRespondToSelector:@selector(acceleratorPort)])
		return 0;
	IMP up = [HakiosMetalDevice instanceMethodForSelector:@selector(acceleratorPort)];
	return ((unsigned int (*)(id, SEL))up)(self, @selector(acceleratorPort));
}

- (instancetype)initWithAcceleratorPort:(io_service_t)port
{
	const char *me = getprogname();
	char args[1024] = "";
	size_t len = sizeof(args) - 1;
	(void)sysctlbyname("kern.bootargs", args, &len, NULL, 0);
	bool ok = strstr(args, "b2l_panmetal_all=1") != NULL ||
	    (me != NULL && strcmp(me, "WindowServer") == 0);
	if (!ok) {
		/* No device for this process. Not released: -[_MTLDevice dealloc] on an object _MTLDevice never
		 * initialised crashed processes on iOS (B1L-0085..0087). */
		return nil;
	}
	psay("%s (pid %d) asks for a device", me, getpid());
	self = [super initWithAcceleratorPort:port];
	psay("device %s", self != nil ? "made" : "NOT made");
	if (self != nil && me != NULL && strcmp(me, "WindowServer") == 0 && b2l_ws_sw_on()) {
		static dispatch_once_t once;
		dispatch_once(&once, ^{
			dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 25 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{
				b2l_ws_force_software("25 s");
			});
			dispatch_after(dispatch_time(DISPATCH_TIME_NOW, 120 * NSEC_PER_SEC), dispatch_get_main_queue(), ^{
				b2l_ws_force_software("120 s");
			});
		});
	}
	return self;
}

/* MTLIOAccelDevice: Metal hands the device its accelerator service object; kept, as Apple's base class keeps it */
- (void)_setAcceleratorService:(id)service
{
	PM_ONCE("_setAcceleratorService:");
	if (service != _b2lAcceleratorService) {
		[service retain];
		[_b2lAcceleratorService release];
		_b2lAcceleratorService = service;
	}
	psay("accelerator service %s", service != nil ? object_getClassName(service) : "(nil)");
}

- (void)updateGPUSelectionProperties
{
	PM_ONCE("updateGPUSelectionProperties");
}

/* where the GPU is, for GPU selection: built in, low power, not removable, alone */
PM_U64(location, 0)                     /* MTLDeviceLocationBuiltIn */
PM_U64(locationNumber, 0)
PM_U64(maxTransferRate, 0)              /* built in: no transfer link */
PM_U64(peerGroupID, 0)
PM_U32(peerCount, 0)
PM_U32(peerIndex, 0)
PM_BOOL(isLowPower, YES)
PM_BOOL(lowPower, YES)
PM_BOOL(isHeadless, NO)
PM_BOOL(headless, NO)
PM_BOOL(isRemovable, NO)
PM_BOOL(removable, NO)
PM_BOOL(isBuiltIn, YES)
PM_BOOL(isSlotted, NO)
PM_BOOL(isSystemDefaultDevice, YES)
PM_BOOL(systemDefaultDevice, YES)
PM_BOOL(supportLazyInitialization, NO)

/* features the driver does not back yet */
PM_BOOL(depth24Stencil8PixelFormatSupported, NO)
PM_BOOL(framebufferReadSupported, NO)
PM_BOOL(ASTCPixelFormatsSupported, NO)
PM_BOOL(ClampToHalfBorderSupported, NO)
PM_BOOL(CustomBorderColorSupported, NO)
PM_BOOL(magicMipmapSupported, NO)
PM_BOOL(programmableSamplePositionsSupported, NO)
PM_BOOL(quadDataSharingSupported, NO)

/* IOSurface display modes (MTLIOAccelDevice): none known */
- (int)getSurfaceMode:(unsigned long long *)mode width:(unsigned int *)width height:(unsigned int *)height
		forId:(unsigned int)surfaceId
{
	PM_ONCE("getSurfaceMode:width:height:forId:");
	(void)surfaceId;
	if (mode)
		*mode = 0;
	if (width)
		*width = 0;
	if (height)
		*height = 0;
	return -1;
}

- (id)copyIOSurfaceSharedTextureProperties:(id)properties
{
	PM_ONCE("copyIOSurfaceSharedTextureProperties:");
	return [properties retain];
}
@end
