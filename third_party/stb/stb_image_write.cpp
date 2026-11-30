// The one translation unit that compiles stb_image_write: PNG and JPEG written to memory (through callbacks) only.
#define STB_IMAGE_WRITE_IMPLEMENTATION
#define STBI_WRITE_NO_STDIO
#include "stb_image_write.h"
