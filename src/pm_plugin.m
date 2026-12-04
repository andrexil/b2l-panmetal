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

@implementation B2LPanMetalDevice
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
