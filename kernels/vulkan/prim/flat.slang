#pragma once

// A flat kernel's lanes past `PIE_FLAT_SPAN` ride the y axis: the host lays
// rows of `PIE_FLAT_SPAN` lanes (32768 workgroups of 256, under the 65535 a
// dimension may launch) over y where one dimension does not hold them
// (`flat_grid`), and the kernel reads its lane as `PIE_FLAT_LANE`.
#ifndef PIE_FLAT_SPAN
#define PIE_FLAT_SPAN 8388608u
#define PIE_FLAT_LANE(gid) ((gid).x + (gid).y * PIE_FLAT_SPAN)
#endif
