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
 */
#import <Foundation/Foundation.h>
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

@interface B2LPanMetalDevice : HakiosMetalDevice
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
@end
