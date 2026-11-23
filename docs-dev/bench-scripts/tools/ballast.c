// ballast <MiB> <seconds> [device-name-substring, default "Arc"]
// holds N MiB of device-local memory on the first Vulkan device whose name contains the substring (e.g. Arc, 3090, 6900),
// prints READY, and exits by itself after T seconds. Build: gcc ballast.c -o ballast -lvulkan. Never kill it while a test runs.
#include <vulkan/vulkan.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#define CK(x) do { VkResult r_ = (x); if (r_ != VK_SUCCESS) { fprintf(stderr, "%s failed: %d\n", #x, r_); return 1; } } while (0)
int main(int argc, char ** argv) {
    unsigned long mib = argc > 1 ? strtoul(argv[1], 0, 10) : 1024; unsigned secs = argc > 2 ? atoi(argv[2]) : 60; const char * want = argc > 3 ? argv[3] : "Arc";
    VkApplicationInfo ai = { VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "ballast", 1, "none", 1, VK_API_VERSION_1_1 };
    VkInstanceCreateInfo ici = { VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &ai, 0, 0, 0, 0 };
    VkInstance inst; CK(vkCreateInstance(&ici, 0, &inst));
    uint32_t n = 0; vkEnumeratePhysicalDevices(inst, &n, 0); VkPhysicalDevice pd[8]; if (n > 8) n = 8; vkEnumeratePhysicalDevices(inst, &n, pd);
    int sel = -1; for (uint32_t i = 0; i < n; i++) { VkPhysicalDeviceProperties p; vkGetPhysicalDeviceProperties(pd[i], &p); if (strstr(p.deviceName, want)) sel = i; }
    if (sel < 0) { fprintf(stderr, "no matching device\n"); return 1; }
    float prio = 1; VkDeviceQueueCreateInfo qci = { VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, 0, 1, &prio };
    uint32_t nq = 0; vkGetPhysicalDeviceQueueFamilyProperties(pd[sel], &nq, 0); VkQueueFamilyProperties qp[16]; if (nq > 16) nq = 16; vkGetPhysicalDeviceQueueFamilyProperties(pd[sel], &nq, qp);
    for (uint32_t i = 0; i < nq; i++) if (qp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { qci.queueFamilyIndex = i; break; }
    VkDeviceCreateInfo dci = { VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, 0, 0, 1, &qci, 0, 0, 0, 0, 0 };
    VkDevice dev; CK(vkCreateDevice(pd[sel], &dci, 0, &dev)); VkQueue q; vkGetDeviceQueue(dev, qci.queueFamilyIndex, 0, &q);
    VkPhysicalDeviceMemoryProperties mp; vkGetPhysicalDeviceMemoryProperties(pd[sel], &mp);
    VkCommandPoolCreateInfo cpi = { VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, 0, qci.queueFamilyIndex }; VkCommandPool pool; CK(vkCreateCommandPool(dev, &cpi, 0, &pool));
    VkCommandBufferAllocateInfo cai = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1 }; VkCommandBuffer cb;
    unsigned long left = mib; const unsigned long chunk = 512;
    while (left) {
        unsigned long c = left < chunk ? left : chunk; VkDeviceSize sz = c << 20;
        VkBufferCreateInfo bi = { VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, 0, 0, sz, VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_SHARING_MODE_EXCLUSIVE, 0, 0 }; VkBuffer b; CK(vkCreateBuffer(dev, &bi, 0, &b));
        VkMemoryRequirements mr; vkGetBufferMemoryRequirements(dev, b, &mr); int mt = -1;
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++) if ((mr.memoryTypeBits & (1u << i)) && mp.memoryTypes[i].propertyFlags == VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) { mt = i; break; }
        if (mt < 0) for (uint32_t i = 0; i < mp.memoryTypeCount; i++) if ((mr.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) { mt = i; break; }
        VkMemoryAllocateInfo mai = { VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, mr.size, (uint32_t) mt }; VkDeviceMemory m; CK(vkAllocateMemory(dev, &mai, 0, &m)); CK(vkBindBufferMemory(dev, b, m, 0));
        CK(vkAllocateCommandBuffers(dev, &cai, &cb)); VkCommandBufferBeginInfo bgi = { VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, 0, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, 0 };
        CK(vkBeginCommandBuffer(cb, &bgi)); vkCmdFillBuffer(cb, b, 0, VK_WHOLE_SIZE, 0x5a5a5a5a); CK(vkEndCommandBuffer(cb));
        VkSubmitInfo si = { VK_STRUCTURE_TYPE_SUBMIT_INFO, 0, 0, 0, 0, 1, &cb, 0, 0 }; CK(vkQueueSubmit(q, 1, &si, 0)); CK(vkQueueWaitIdle(q));
        left -= c;
    }
    printf("READY %lu MiB\n", mib); fflush(stdout); sleep(secs); return 0;
}
