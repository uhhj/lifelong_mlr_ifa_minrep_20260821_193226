// The USB monitor updates the accepted status under the same lock used at serial write time.
#include <sys/file.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <ctime>
#include <unistd.h>

class BenchWritePermit {
public:
    explicit BenchWritePermit(bool expect_enabled) : fd(open("/trial/decision.lock", O_RDONLY)) {
        if (fd < 0) return;
        struct stat s{};
        const char *state = expect_enabled ? "/trial/enabled_ready" : "/trial/disabled_ready";
        const long long deadline = ns(CLOCK_MONOTONIC) + 25000000;
        while (ns(CLOCK_MONOTONIC) < deadline) {
            if (access("/trial/guard_stop", F_OK) == 0) return;
            if (flock(fd, LOCK_SH | LOCK_NB) == 0) {
                if (access("/trial/guard_stop", F_OK) == 0) return;
                if (stat(state, &s) == 0) {
                    const long long age = ns(CLOCK_REALTIME) - (s.st_mtim.tv_sec*1000000000LL + s.st_mtim.tv_nsec);
                    if (age >= 0 && age < 25000000) { allowed = true; return; }
                }
                flock(fd, LOCK_UN);
            }
            usleep(400);
        }
    }
    ~BenchWritePermit() { if (fd >= 0) close(fd); }
    bool allowed = false;
private:
    static long long ns(clockid_t id) {
        struct timespec value{};
        clock_gettime(id, &value);
        return value.tv_sec*1000000000LL+value.tv_nsec;
    }
    int fd;
};
