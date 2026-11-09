#pragma once
namespace kittenlearn {
inline thread_local bool grad_enabled = true;
class NoGradGuard {
public:
  NoGradGuard() : previous_(grad_enabled) { grad_enabled = false; }
  ~NoGradGuard() { grad_enabled = previous_; }
  NoGradGuard(const NoGradGuard &) = delete;
  NoGradGuard &operator=(const NoGradGuard &) = delete;

private:
  bool previous_;
};
} // namespace kittenlearn
