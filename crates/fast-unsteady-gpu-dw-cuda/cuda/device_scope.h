// MIT License — makes one CUDA device current for a scope and gives the caller's back at its end.
//
// CUDA's current device belongs to the calling thread. An entry point of a handle has to select
// the handle's device, because the caller may have worked on another one since the handle was
// created, and has to leave the caller's selection as it found it.
//
// `Api` supplies `Error get(int*)`, `Error set(int)` and the success value `Ok`; the plugin uses
// the CUDA runtime, the host test a fake.
#ifndef FAST_UNSTEADY_DEVICE_SCOPE_H
#define FAST_UNSTEADY_DEVICE_SCOPE_H

template <class Api>
class BasicDeviceScope {
  public:
    using Error = typename Api::Error;

    explicit BasicDeviceScope(int device) {
        status_ = Api::get(&prior_);
        if (status_ != Api::Ok) return;
        if (prior_ == device) return;
        status_ = Api::set(device);
        restore_ = true;
    }
    ~BasicDeviceScope() {
        if (restore_) (void)Api::set(prior_);
    }
    BasicDeviceScope(const BasicDeviceScope&) = delete;
    BasicDeviceScope& operator=(const BasicDeviceScope&) = delete;

    // Not `Ok` when the device could not be made current. The scope must not be used then.
    Error status() const { return status_; }

  private:
    int prior_ = 0;
    bool restore_ = false;
    Error status_ = Api::Ok;
};

#endif  // FAST_UNSTEADY_DEVICE_SCOPE_H
