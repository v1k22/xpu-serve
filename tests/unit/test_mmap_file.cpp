#include <doctest/doctest.h>

#include "util/mmap_file.h"

TEST_CASE("the host's memory is known") {
    CHECK(xs::host_memory_bytes() > (size_t{64} << 20));
}
