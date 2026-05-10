import numpy as np
import vulkan as vk
import xxhash


class MeteorCL:
    def __init__(self, app_name):

        self.instance = self._create_instance(app_name)

        self.physical_device = self._pick_physical_device()

        (
            self.device,
            self.compute_queue_index
        ) = self._create_device()

        self.queue = vk.vkGetDeviceQueue(
            self.device,
            self.compute_queue_index,
            0
        )
    @staticmethod
    def create_storage_buffer(ctx, size):
        return DataBuffer(
            ctx,
            size=size,
            usage=(
                    vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                    vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            ),
            memory_flags=(
                    vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                    vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            ),
            persistent_map=True
        )
    def create_fence(self, fence_info = vk.VkFenceCreateInfo(
        sType=vk.VK_STRUCTURE_TYPE_FENCE_CREATE_INFO
    )):
        return vk.vkCreateFence(
            self.device,
            fence_info,
            None
        )

    def destroy_fence(self, fence):
        vk.vkDestroyFence(
            self.device,
            fence,
            None
        )
    @staticmethod
    def _create_instance(name):
        app_info = vk.VkApplicationInfo(
            sType=vk.VK_STRUCTURE_TYPE_APPLICATION_INFO,
            pApplicationName=name,
            applicationVersion=1,
            pEngineName="Meteor Engine",
            engineVersion=1_0,
            apiVersion=vk.VK_API_VERSION_1_0
        )

        enabled_extensions = [
            b"VK_KHR_portability_enumeration"
        ]

        create_info = vk.VkInstanceCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            pApplicationInfo=app_info,
            enabledExtensionCount=len(enabled_extensions),
            ppEnabledExtensionNames=enabled_extensions,
            flags=vk.VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR
        )

        return vk.vkCreateInstance(create_info, None)
    def _pick_physical_device(self):
        devices = vk.vkEnumeratePhysicalDevices(
            self.instance
        )

        if not devices:
            raise RuntimeError(
                "No Vulkan physical devices found"
            )

        return devices[0]
    def _create_device(self):
        queue_families = (
            vk.vkGetPhysicalDeviceQueueFamilyProperties(
                self.physical_device
            )
        )

        compute_queue_index = None

        for i, queue_family in enumerate(queue_families):
            if (
                    queue_family.queueFlags &
                    vk.VK_QUEUE_COMPUTE_BIT
            ):
                compute_queue_index = i
                break

        if compute_queue_index is None:
            raise RuntimeError(
                "No compute queue family found"
            )

        priorities = [1.0]

        queue_info = vk.VkDeviceQueueCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
            queueFamilyIndex=compute_queue_index,
            queueCount=1,
            pQueuePriorities=priorities
        )

        device_info = vk.VkDeviceCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
            queueCreateInfoCount=1,
            pQueueCreateInfos=[queue_info]
        )

        device = vk.vkCreateDevice(
            self.physical_device,
            device_info,
            None
        )

        return device, compute_queue_index
    def create_command_pool(self):
        info = vk.VkCommandPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            queueFamilyIndex=self.compute_queue_index,
            flags=vk.VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT
        )

        return vk.vkCreateCommandPool(
            self.device,
            info,
            None
        )
    def create_command_buffer(self, command_pool):
        alloc_info = vk.VkCommandBufferAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            commandPool=command_pool,
            level=vk.VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            commandBufferCount=1
        )

        return vk.vkAllocateCommandBuffers(
            self.device,
            alloc_info
        )[0]
    @staticmethod
    def reset_command_buffer(command_buffer):
        vk.vkResetCommandBuffer(command_buffer, 0)
    def reset_command_pool(self, command_pool):
        vk.vkResetCommandPool(self.device, command_pool, 0)
class CommandBatch:
    def __init__(self, ctx, cmd):
        self.ctx = ctx
        self.cmd = cmd

        begin_info = vk.VkCommandBufferBeginInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO
        )

        vk.vkBeginCommandBuffer(self.cmd, begin_info)
    def bind_pipeline(self, pipeline):
        vk.vkCmdBindPipeline(
            self.cmd,
            vk.VK_PIPELINE_BIND_POINT_COMPUTE,
            pipeline.pipeline
        )
    def bind_descriptor(self, layout, set_):
        vk.vkCmdBindDescriptorSets(
            self.cmd,
            vk.VK_PIPELINE_BIND_POINT_COMPUTE,
            layout,
            0,
            1,
            [set_],
            0,
            None
        )
    def wait_fence(self, fence, timeout=1_000_000_000):
            vk.vkWaitForFences(
                self.ctx.device,
                1,
                [fence],
                vk.VK_TRUE,
                timeout
            )
    def dispatch(self, x, y=1, z=1):
        vk.vkCmdDispatch(self.cmd, x, y, z)
    def end(self):
        vk.vkEndCommandBuffer(self.cmd)
    def wait_barrier(
            self,
            barrier,
            src_stage=vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            dst_stage=vk.VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
    ):
        vk.vkCmdPipelineBarrier(
            self.cmd,
            src_stage,
            dst_stage,
            0,
            1,
            [barrier],
            0,
            None,
            0,
            None
        )
    @staticmethod
    def create_memory_barrier(src_access=vk.VK_ACCESS_SHADER_WRITE_BIT,
                              dst_access=(
                                      vk.VK_ACCESS_SHADER_READ_BIT |
                                      vk.VK_ACCESS_SHADER_WRITE_BIT
                       )):
        return vk.VkMemoryBarrier(
            sType=vk.VK_STRUCTURE_TYPE_MEMORY_BARRIER,
            srcAccessMask=src_access,
            dstAccessMask=dst_access
        )
    def queue_submit(self, fence):
        submit_info = vk.VkSubmitInfo(
            sType=vk.VK_STRUCTURE_TYPE_SUBMIT_INFO,
            commandBufferCount=1,
            pCommandBuffers=[self.cmd]
        )

        vk.vkQueueSubmit(
            self.ctx.queue,
            1,
            [submit_info],
            fence
        )
class DataBuffer:
    def __init__(
            self,
            ctx,
            size,
            usage=vk.VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            memory_flags=vk.VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT,
            persistent_map=True
    ):
        self.ctx = ctx
        self.size = size
        self.usage = usage
        self.memory_flags = memory_flags
        self.persistent_map = persistent_map

        self.buffer = self._create_buffer()
        self.memory = self._allocate_memory()

        vk.vkBindBufferMemory(
            self.ctx.device,
            self.buffer,
            self.memory,
            0
        )

        self.mapped = None

        if persistent_map:
            self.mapped = vk.vkMapMemory(
                self.ctx.device,
                self.memory,
                0,
                self.size,
                0
            )

    def _create_buffer(self):
        buffer_info = vk.VkBufferCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            size=self.size,
            usage=self.usage,
            sharingMode=vk.VK_SHARING_MODE_EXCLUSIVE
        )

        return vk.vkCreateBuffer(
            self.ctx.device,
            buffer_info,
            None
        )

    def _allocate_memory(self):
        requirements = vk.vkGetBufferMemoryRequirements(
            self.ctx.device,
            self.buffer
        )

        memory_props = (
            vk.vkGetPhysicalDeviceMemoryProperties(
                self.ctx.physical_device
            )
        )

        memory_type_index = None

        for i in range(memory_props.memoryTypeCount):
            supported = (
                    requirements.memoryTypeBits &
                    (1 << i)
            )

            if not supported:
                continue

            flags = (
                memory_props.memoryTypes[i]
                .propertyFlags
            )

            if (
                    flags & self.memory_flags
            ) == self.memory_flags:
                memory_type_index = i
                break

        if memory_type_index is None:
            raise RuntimeError(
                "No suitable memory type found"
            )

        alloc_info = vk.VkMemoryAllocateInfo(
            sType=vk.VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            allocationSize=requirements.size,
            memoryTypeIndex=memory_type_index
        )

        return vk.vkAllocateMemory(
            self.ctx.device,
            alloc_info,
            None
        )

    def map(self):
        if self.mapped is not None:
            return self.mapped

        self.mapped = vk.vkMapMemory(
            self.ctx.device,
            self.memory,
            0,
            self.size,
            0
        )

        return self.mapped

    def unmap(self):
        if self.mapped is not None:
            vk.vkUnmapMemory(
                self.ctx.device,
                self.memory
            )

            self.mapped = None

    def upload(self, array, offset=0):
        array = np.ascontiguousarray(array)

        size = array.nbytes

        if offset + size > self.size:
            raise ValueError(
                "Upload exceeds buffer size"
            )

        mapped = self.map()

        mapped[offset:offset + size] = array.tobytes()

        if not self.persistent_map:
            self.unmap()

    def get_result(self, dtype, count, offset=0):
        mapped = self.map()

        size = np.dtype(dtype).itemsize * count

        result = np.frombuffer(
            mapped[offset:offset + size],
            dtype=dtype,
            count=count
        ).copy()

        if not self.persistent_map:
            self.unmap()

        return result

    def destroy(self):
        self.unmap()

        vk.vkDestroyBuffer(
            self.ctx.device,
            self.buffer,
            None
        )

        vk.vkFreeMemory(
            self.ctx.device,
            self.memory,
            None
        )

    @staticmethod
    def create_staging_buffer(ctx, size):
        return DataBuffer(
            ctx,
            size=size,
            usage=vk.VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
            memory_flags=(
                    vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                    vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            ),
            persistent_map=True
        )

    @staticmethod
    def create_readback_buffer(ctx, size):
        return DataBuffer(
            ctx,
            size=size,
            usage=vk.VK_BUFFER_USAGE_TRANSFER_DST_BIT,
            memory_flags=(
                    vk.VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                    vk.VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            ),
            persistent_map=True
        )
class ComputePipeline:
    _pipeline_cache = {}
    _vk_pipeline_cache_data = None  # in-memory only

    def __init__(self, ctx, shader_code, sm=None):
        self.ctx = ctx

        self.shader_hash = xxhash.xxh64(shader_code).hexdigest()

        if not hasattr(ctx, "_vk_pipeline_cache"):
            ctx._vk_pipeline_cache = self._create_or_load_pipeline_cache()

        pipeline_cache = ctx._vk_pipeline_cache

        shader_info = vk.VkShaderModuleCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            codeSize=shader_code.nbytes if hasattr(shader_code, "nbytes") else len(shader_code),
            pCode=shader_code
        )

        shader_module = sm or vk.vkCreateShaderModule(
            ctx.device,
            shader_info,
            None
        )

        binding = vk.VkDescriptorSetLayoutBinding(
            binding=0,
            descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1,
            stageFlags=vk.VK_SHADER_STAGE_COMPUTE_BIT
        )

        layout_info = vk.VkDescriptorSetLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            bindingCount=1,
            pBindings=[binding]
        )

        self.descriptor_layout = vk.vkCreateDescriptorSetLayout(
            ctx.device,
            layout_info,
            None
        )

        pipeline_layout_info = vk.VkPipelineLayoutCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            setLayoutCount=1,
            pSetLayouts=[self.descriptor_layout]
        )

        self.pipeline_layout = vk.vkCreatePipelineLayout(
            ctx.device,
            pipeline_layout_info,
            None
        )

        stage_info = vk.VkPipelineShaderStageCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            stage=vk.VK_SHADER_STAGE_COMPUTE_BIT,
            module=shader_module,
            pName="main"
        )

        pipeline_info = vk.VkComputePipelineCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            stage=stage_info,
            layout=self.pipeline_layout
        )

        self.pipeline = vk.vkCreateComputePipelines(
            ctx.device,
            pipeline_cache,
            1,
            [pipeline_info],
            None
        )[0]

        if sm is None:
            vk.vkDestroyShaderModule(ctx.device, shader_module, None)

        self.descriptor_pool = self._create_descriptor_pool()

        ComputePipeline._pipeline_cache[self.shader_hash] = self.pipeline

    # -----------------------------
    # In-memory VkPipelineCache
    # -----------------------------

    def _create_or_load_pipeline_cache(self):
        data = ComputePipeline._vk_pipeline_cache_data

        if data:
            cache_info = vk.VkPipelineCacheCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
                initialDataSize=len(data),
                pInitialData=data
            )
        else:
            cache_info = vk.VkPipelineCacheCreateInfo(
                sType=vk.VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
                initialDataSize=0,
                pInitialData=None
            )

        return vk.vkCreatePipelineCache(self.ctx.device, cache_info, None)

    def save_pipeline_cache(self):
        if not hasattr(self.ctx, "_vk_pipeline_cache"):
            return

        ComputePipeline._vk_pipeline_cache_data = vk.vkGetPipelineCacheData(
            self.ctx.device,
            self.ctx._vk_pipeline_cache
        )

    def destroy(self):
        self.save_pipeline_cache()
    def allocate_descriptor_set(self):
        alloc_info = vk.VkDescriptorSetAllocateInfo(
            sType=(
                vk.VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO
            ),
            descriptorPool=self.descriptor_pool,
            descriptorSetCount=1,
            pSetLayouts=[self.descriptor_layout]
        )
        return vk.vkAllocateDescriptorSets(
            self.ctx.device,
            alloc_info
        )[0]
    def update_descriptor_set(self, descriptor_set, buffer):
        buffer_info = vk.VkDescriptorBufferInfo(
            buffer=buffer.buffer,
            offset=0,
            range=buffer.size
        )

        write = vk.VkWriteDescriptorSet(
            sType=vk.VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
            dstSet=descriptor_set,
            dstBinding=0,
            dstArrayElement=0,
            descriptorType=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=1,
            pBufferInfo=buffer_info
        )

        vk.vkUpdateDescriptorSets(
            self.ctx.device,
            1,
            [write],
            0,
            None
        )
    def _create_descriptor_pool(self):
        pool_size = vk.VkDescriptorPoolSize(
            type=vk.VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptorCount=16
        )

        info = vk.VkDescriptorPoolCreateInfo(
            sType=vk.VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            maxSets=16,
            poolSizeCount=1,
            pPoolSizes=[pool_size]
        )

        return vk.vkCreateDescriptorPool(
            self.ctx.device,
            info,
            None
        )