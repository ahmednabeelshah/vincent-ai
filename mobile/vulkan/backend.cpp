// Vincent experimental Vulkan FP32 GEMM. No CPU fallback.
#include <vulkan/vulkan.h>
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
thread_local std::string error;
void check(VkResult r,const char* op) {
    if(r!=VK_SUCCESS) throw std::runtime_error(std::string(op)+": VkResult "+std::to_string(r));
}
struct Plan;
struct Context {
    VkInstance instance{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    VkQueue queue{};
    uint32_t family{};
    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem{};
    VkDescriptorSetLayout set_layout{};
    VkPipelineLayout layout{};
    VkShaderModule shader{};
    VkPipeline pipeline{};
    std::mutex lock;
    std::vector<std::shared_ptr<Plan>> cache;
    uint64_t hits=0, misses=0, cached_bytes=0;
    bool poisoned=false;
    ~Context(){
        if(device){
            vkDeviceWaitIdle(device);
            cache.clear();
            if(pipeline) vkDestroyPipeline(device,pipeline,nullptr);
            if(shader) vkDestroyShaderModule(device,shader,nullptr);
            if(layout) vkDestroyPipelineLayout(device,layout,nullptr);
            if(set_layout) vkDestroyDescriptorSetLayout(device,set_layout,nullptr);
            vkDestroyDevice(device,nullptr);
        }
        if(instance) vkDestroyInstance(instance,nullptr);
    }
    void init(const char* path,bool software){
        if(!path) throw std::runtime_error("Missing shader path");
        VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
        app.pApplicationName="Vincent mobile Vulkan"; app.apiVersion=VK_API_VERSION_1_1;
        VkInstanceCreateInfo ci{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO}; ci.pApplicationInfo=&app;
        check(vkCreateInstance(&ci,nullptr,&instance),"vkCreateInstance");
        uint32_t count=0;
        check(vkEnumeratePhysicalDevices(instance,&count,nullptr),"enumerate devices");
        std::vector<VkPhysicalDevice> devices(count);
        check(vkEnumeratePhysicalDevices(instance,&count,devices.data()),"enumerate devices");
        for(auto d:devices){
            VkPhysicalDeviceProperties p{}; vkGetPhysicalDeviceProperties(d,&p);
            if(p.apiVersion<VK_API_VERSION_1_1) continue;
            bool hardware=p.deviceType==VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
                          p.deviceType==VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU;
            if(!hardware && !(software && p.deviceType==VK_PHYSICAL_DEVICE_TYPE_CPU)) continue;
            uint32_t qn=0; vkGetPhysicalDeviceQueueFamilyProperties(d,&qn,nullptr);
            std::vector<VkQueueFamilyProperties> qs(qn);
            vkGetPhysicalDeviceQueueFamilyProperties(d,&qn,qs.data());
            for(uint32_t q=0;q<qn;q++){
                if(qs[q].queueCount && (qs[q].queueFlags&VK_QUEUE_COMPUTE_BIT)){
                    physical=d; props=p; family=q; break;
                }
            }
            if(physical) break;
        }
        if(!physical) throw std::runtime_error("No eligible Vulkan compute device; CPU fallback forbidden");
        vkGetPhysicalDeviceMemoryProperties(physical,&mem);
        if(props.limits.maxComputeWorkGroupInvocations<64 ||
           props.limits.maxComputeWorkGroupSize[0]<8 || props.limits.maxComputeWorkGroupSize[1]<8 ||
           props.limits.maxComputeSharedMemorySize<512 || props.limits.maxPushConstantsSize<20)
            throw std::runtime_error("Insufficient Vulkan compute limits");
        float priority=1;
        VkDeviceQueueCreateInfo qi{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
        qi.queueFamilyIndex=family; qi.queueCount=1; qi.pQueuePriorities=&priority;
        VkDeviceCreateInfo di{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
        di.queueCreateInfoCount=1; di.pQueueCreateInfos=&qi;
        check(vkCreateDevice(physical,&di,nullptr,&device),"vkCreateDevice");
        vkGetDeviceQueue(device,family,0,&queue);
        std::array<VkDescriptorSetLayoutBinding,3> bindings{};
        for(uint32_t i=0;i<3;i++){
            bindings[i].binding=i; bindings[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[i].descriptorCount=1; bindings[i].stageFlags=VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo si{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
        si.bindingCount=3; si.pBindings=bindings.data();
        check(vkCreateDescriptorSetLayout(device,&si,nullptr,&set_layout),"descriptor layout");
        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT,0,20};
        VkPipelineLayoutCreateInfo li{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
        li.setLayoutCount=1; li.pSetLayouts=&set_layout; li.pushConstantRangeCount=1; li.pPushConstantRanges=&range;
        check(vkCreatePipelineLayout(device,&li,nullptr,&layout),"pipeline layout");
        std::ifstream f(path,std::ios::binary|std::ios::ate);
        if(!f) throw std::runtime_error("Cannot open SPIR-V shader");
        auto length=f.tellg();
        if(length<20 || length>1024*1024 || static_cast<uint64_t>(length)%4)
            throw std::runtime_error("Invalid SPIR-V size");
        std::vector<uint32_t> code(static_cast<size_t>(length)/4);
        f.seekg(0); f.read(reinterpret_cast<char*>(code.data()),static_cast<std::streamsize>(length));
        if(!f || code[0]!=0x07230203) throw std::runtime_error("Invalid SPIR-V");
        VkShaderModuleCreateInfo sm{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        sm.codeSize=code.size()*4; sm.pCode=code.data();
        check(vkCreateShaderModule(device,&sm,nullptr,&shader),"shader");
        VkComputePipelineCreateInfo pc{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        pc.stage.sType=VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        pc.stage.stage=VK_SHADER_STAGE_COMPUTE_BIT; pc.stage.module=shader; pc.stage.pName="main";
        pc.layout=layout;
        check(vkCreateComputePipelines(device,VK_NULL_HANDLE,1,&pc,nullptr,&pipeline),"compute pipeline");
    }
};
struct Buffer {
    Context& ctx;
    VkBuffer buffer{};
    VkDeviceMemory memory{};
    void* mapped{};
    VkDeviceSize bytes{};
    explicit Buffer(Context& c):ctx(c){}
    ~Buffer(){
        if(mapped) vkUnmapMemory(ctx.device,memory);
        if(buffer) vkDestroyBuffer(ctx.device,buffer,nullptr);
        if(memory) vkFreeMemory(ctx.device,memory,nullptr);
    }
    void init(VkDeviceSize n){
        bytes=n;
        VkBufferCreateInfo bi{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bi.size=n; bi.usage=VK_BUFFER_USAGE_STORAGE_BUFFER_BIT; bi.sharingMode=VK_SHARING_MODE_EXCLUSIVE;
        check(vkCreateBuffer(ctx.device,&bi,nullptr,&buffer),"buffer");
        VkMemoryRequirements req{}; vkGetBufferMemoryRequirements(ctx.device,buffer,&req);
        const auto flags=VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT|VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        uint32_t i=0;
        for(;i<ctx.mem.memoryTypeCount;i++)
            if((req.memoryTypeBits&(1u<<i)) && (ctx.mem.memoryTypes[i].propertyFlags&flags)==flags) break;
        if(i==ctx.mem.memoryTypeCount) throw std::runtime_error("No host-coherent storage buffer memory");
        VkMemoryAllocateInfo ai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        ai.allocationSize=req.size; ai.memoryTypeIndex=i;
        check(vkAllocateMemory(ctx.device,&ai,nullptr,&memory),"allocate");
        check(vkBindBufferMemory(ctx.device,buffer,memory,0),"bind");
        check(vkMapMemory(ctx.device,memory,0,n,0,&mapped),"map");
    }
};
struct Dispatch {
    Context& ctx;
    VkCommandPool commands{};
    VkDescriptorPool descriptors{};
    VkFence fence{};
    bool pending=false;
    explicit Dispatch(Context& c):ctx(c){}
    ~Dispatch(){
        if(pending) vkDeviceWaitIdle(ctx.device);
        if(fence) vkDestroyFence(ctx.device,fence,nullptr);
        if(commands) vkDestroyCommandPool(ctx.device,commands,nullptr);
        if(descriptors) vkDestroyDescriptorPool(ctx.device,descriptors,nullptr);
    }
};
struct Plan {
    Context& c;
    Buffer x,y,z;
    Dispatch job;
    VkCommandBuffer cb{};
    std::array<uint32_t,5> dims;
    uint64_t bytes;
    Plan(Context& ctx,uint32_t m,uint32_t n,uint32_t k,uint32_t ta,uint32_t tb):
        c(ctx),x(ctx),y(ctx),z(ctx),job(ctx),dims{m,n,k,ta,tb},
        bytes((uint64_t(m)*k+uint64_t(k)*n+uint64_t(m)*n)*4) {
        const uint64_t as=uint64_t(m)*k*4, bs=uint64_t(k)*n*4, cs=uint64_t(m)*n*4;
        x.init(as); y.init(bs); z.init(cs);
    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,3};
    VkDescriptorPoolCreateInfo dpi{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpi.maxSets=1; dpi.poolSizeCount=1; dpi.pPoolSizes=&size;
    check(vkCreateDescriptorPool(c.device,&dpi,nullptr,&job.descriptors),"descriptor pool");
    VkDescriptorSetAllocateInfo dai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dai.descriptorPool=job.descriptors; dai.descriptorSetCount=1; dai.pSetLayouts=&c.set_layout;
    VkDescriptorSet ds{}; check(vkAllocateDescriptorSets(c.device,&dai,&ds),"descriptor set");
    std::array<VkDescriptorBufferInfo,3> infos{{{x.buffer,0,as},{y.buffer,0,bs},{z.buffer,0,cs}}};
    std::array<VkWriteDescriptorSet,3> writes{};
    for(uint32_t i=0;i<3;i++){
        writes[i].sType=VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET; writes[i].dstSet=ds;
        writes[i].dstBinding=i; writes[i].descriptorCount=1;
        writes[i].descriptorType=VK_DESCRIPTOR_TYPE_STORAGE_BUFFER; writes[i].pBufferInfo=&infos[i];
    }
    vkUpdateDescriptorSets(c.device,3,writes.data(),0,nullptr);
    VkCommandPoolCreateInfo pi{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO}; pi.queueFamilyIndex=c.family;
    check(vkCreateCommandPool(c.device,&pi,nullptr,&job.commands),"command pool");
    VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cai.commandPool=job.commands; cai.level=VK_COMMAND_BUFFER_LEVEL_PRIMARY; cai.commandBufferCount=1;
    check(vkAllocateCommandBuffers(c.device,&cai,&cb),"command buffer");
    VkCommandBufferBeginInfo begin{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    begin.flags=0;
    check(vkBeginCommandBuffer(cb,&begin),"begin");
    VkMemoryBarrier pre{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    pre.srcAccessMask=VK_ACCESS_HOST_WRITE_BIT; pre.dstAccessMask=VK_ACCESS_SHADER_READ_BIT;
    vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_HOST_BIT,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,0,1,&pre,0,nullptr,0,nullptr);
    vkCmdBindPipeline(cb,VK_PIPELINE_BIND_POINT_COMPUTE,c.pipeline);
    vkCmdBindDescriptorSets(cb,VK_PIPELINE_BIND_POINT_COMPUTE,c.layout,0,1,&ds,0,nullptr);
    uint32_t shape[]{m,n,k,ta,tb};
    vkCmdPushConstants(cb,c.layout,VK_SHADER_STAGE_COMPUTE_BIT,0,sizeof(shape),shape);
    vkCmdDispatch(cb,(n+7)/8,(m+7)/8,1);
    VkMemoryBarrier post{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    post.srcAccessMask=VK_ACCESS_SHADER_WRITE_BIT; post.dstAccessMask=VK_ACCESS_HOST_READ_BIT;
    vkCmdPipelineBarrier(cb,VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,VK_PIPELINE_STAGE_HOST_BIT,0,1,&post,0,nullptr,0,nullptr);
    check(vkEndCommandBuffer(cb),"end");
    VkFenceCreateInfo fi{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO}; check(vkCreateFence(c.device,&fi,nullptr,&job.fence),"fence");

    }
    void run(const float* a,const float* b,float* out){
        std::memcpy(x.mapped,a,x.bytes); std::memcpy(y.mapped,b,y.bytes);
        check(vkResetFences(c.device,1,&job.fence),"reset fence");
        VkSubmitInfo submit{VK_STRUCTURE_TYPE_SUBMIT_INFO}; submit.commandBufferCount=1; submit.pCommandBuffers=&cb;
        check(vkQueueSubmit(c.queue,1,&submit,job.fence),"submit"); job.pending=true;
        check(vkWaitForFences(c.device,1,&job.fence,VK_TRUE,30000000000ull),"wait");
        job.pending=false; std::memcpy(out,z.mapped,z.bytes);
    }
};
void multiply(Context& c,const float* a,const float* b,float* out,uint32_t m,uint32_t n,uint32_t k,uint32_t ta,uint32_t tb){
    if(!a || !b || !out || !m || !n || !k || m>4096 || n>4096 || k>4096 || ta>1 || tb>1)
        throw std::runtime_error("Invalid GEMM inputs");
    const uint64_t as=uint64_t(m)*k*4, bs=uint64_t(k)*n*4, cs=uint64_t(m)*n*4;
    const uint64_t bytes=as+bs+cs, cap=64ull*1024*1024;
    if(bytes>cap || std::max({as,bs,cs})>c.props.limits.maxStorageBufferRange ||
       (n+7)/8>c.props.limits.maxComputeWorkGroupCount[0] ||
       (m+7)/8>c.props.limits.maxComputeWorkGroupCount[1])
        throw std::runtime_error("GEMM resource cap exceeded");
    std::lock_guard<std::mutex> guard(c.lock);
    if(c.poisoned) throw std::runtime_error("Vulkan context failed; reopen explicitly");
    const std::array<uint32_t,5> shape{m,n,k,ta,tb};
    auto it=std::find_if(c.cache.begin(),c.cache.end(),[&](const auto& p){return p->dims==shape;});
    std::shared_ptr<Plan> plan;
    if(it!=c.cache.end()){
        plan=*it; c.cache.erase(it); ++c.hits;
    }else{
        while(!c.cache.empty() && (c.cache.size()>=8 || c.cached_bytes+bytes>cap)){
            c.cached_bytes-=c.cache.front()->bytes; c.cache.erase(c.cache.begin());
        }
        plan=std::make_shared<Plan>(c,m,n,k,ta,tb);
        c.cached_bytes+=bytes; ++c.misses;
    }
    c.cache.push_back(plan);
    try{plan->run(a,b,out);}
    catch(...){c.poisoned=true;throw;}
}

}
extern "C" {
const char* vincent_vk_error(){return error.c_str();}
void* vincent_vk_open(const char* path,int allow_software){
    try {error.clear(); auto c=std::make_unique<Context>(); c->init(path,allow_software==1); return c.release();}
    catch(const std::exception& e){error=e.what();return nullptr;}
}
const char* vincent_vk_device(void* p){return p?static_cast<Context*>(p)->props.deviceName:"";}
int vincent_vk_device_type(void* p){return p?int(static_cast<Context*>(p)->props.deviceType):0;}
uint64_t vincent_vk_cache_hits(void* p){if(!p)return 0;auto& c=*static_cast<Context*>(p);std::lock_guard<std::mutex> g(c.lock);return c.hits;}
uint64_t vincent_vk_cache_misses(void* p){if(!p)return 0;auto& c=*static_cast<Context*>(p);std::lock_guard<std::mutex> g(c.lock);return c.misses;}
uint64_t vincent_vk_cached_bytes(void* p){if(!p)return 0;auto& c=*static_cast<Context*>(p);std::lock_guard<std::mutex> g(c.lock);return c.cached_bytes;}
void vincent_vk_close(void* p){delete static_cast<Context*>(p);}
int vincent_vk_gemm(void* p,const float* a,const float* b,float* out,uint32_t m,uint32_t n,uint32_t k,uint32_t ta,uint32_t tb){
    try{error.clear();if(!p)throw std::runtime_error("No Vulkan context");multiply(*static_cast<Context*>(p),a,b,out,m,n,k,ta,tb);return 0;}
    catch(const std::exception& e){error=e.what();return -1;}
}
}
