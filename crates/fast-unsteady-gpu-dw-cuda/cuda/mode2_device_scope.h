// MIT License. Keep the selected device current for the whole ABI call, including
// cleanup on error. The standalone host build has no CUDA header or runtime.
#pragma once

#if M2_CUDA
#include "cuda_device_scope.h"
#include <optional>
#endif

class Mode2DeviceScope {
  public:
    template<class Engine>
    bool enter(Engine& e) {
#if M2_CUDA
        if (e.on_device) {
            scope.emplace(e.device);
            return cuda_ok(e, scope->status(), "select device");
        }
#endif
        (void)e;
        return true;
    }
  private:
#if M2_CUDA
    std::optional<DeviceScope> scope;
#endif
};
