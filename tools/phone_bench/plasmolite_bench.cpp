// On-device benchmark for the exported PlasmoLite ONNX models. ONNX Runtime C++ API, Android CLI.
// Research prototype, not a medical device. This program makes no network access.
//
//   LD_LIBRARY_PATH=. ./plasmolite_bench --model=plasmolite_fp16.onnx --inputs=field_0.bin[,field_1.bin...]
//       [--ep=cpu|xnnpack] [--threads=4] [--warmup=10] [--runs=100] [--dump=<existing dir>]
//
// Inputs are raw float32 tensors in the model's input shape (written by tools/phone_bench.py prepare). Without
// --inputs a constant tensor is used and the output says "synthetic_input": true. Timed runs cycle over the inputs.
// --dump writes every output of one pass over the inputs as raw float32 (out_<input>_<name>.bin) for the parity check.
// Prints one line: PLASMOLITE_BENCH_JSON {...} with load, first-inference and per-run latencies, and the peak resident
// memory of this process (VmHWM).

#include <onnxruntime_cxx_api.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace {

struct Args {
  std::string model;
  std::vector<std::string> inputs;
  std::string ep = "cpu";
  int threads = 1;
  int warmup = 10;
  int runs = 100;
  std::string dump;
};

std::vector<std::string> split(const std::string& s, char sep) {
  std::vector<std::string> out;
  std::string cur;
  std::istringstream is(s);
  while (std::getline(is, cur, sep)) {
    if (!cur.empty()) out.push_back(cur);
  }
  return out;
}

bool parse(int argc, char** argv, Args& a) {
  for (int i = 1; i < argc; ++i) {
    std::string s = argv[i];
    size_t eq = s.find('=');
    if (s.rfind("--", 0) != 0 || eq == std::string::npos) {
      std::fprintf(stderr, "bad argument (expected --key=value): %s\n", s.c_str());
      return false;
    }
    std::string k = s.substr(2, eq - 2), v = s.substr(eq + 1);
    if (k == "model") a.model = v;
    else if (k == "inputs") a.inputs = split(v, ',');
    else if (k == "ep") a.ep = v;
    else if (k == "threads") a.threads = std::atoi(v.c_str());
    else if (k == "warmup") a.warmup = std::atoi(v.c_str());
    else if (k == "runs") a.runs = std::atoi(v.c_str());
    else if (k == "dump") a.dump = v;
    else {
      std::fprintf(stderr, "unknown option --%s\n", k.c_str());
      return false;
    }
  }
  return !a.model.empty() && a.threads > 0 && a.runs > 0 && a.warmup >= 0 && (a.ep == "cpu" || a.ep == "xnnpack");
}

long status_kb(const char* key) {  // VmRSS / VmHWM of this process, in kB; -1 if unavailable
  std::ifstream f("/proc/self/status");
  std::string line;
  size_t n = std::strlen(key);
  while (std::getline(f, line)) {
    if (line.compare(0, n, key) == 0) return std::atol(line.c_str() + n);
  }
  return -1;
}

bool read_floats(const std::string& path, size_t n, std::vector<float>& out) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", path.c_str());
    return false;
  }
  std::streamsize bytes = f.tellg();
  if (bytes != static_cast<std::streamsize>(n * sizeof(float))) {
    std::fprintf(stderr, "%s: %lld bytes, expected %zu\n", path.c_str(), static_cast<long long>(bytes), n * sizeof(float));
    return false;
  }
  f.seekg(0);
  out.resize(n);
  return static_cast<bool>(f.read(reinterpret_cast<char*>(out.data()), bytes));
}

std::string esc(const std::string& s) {
  std::string o;
  for (char c : s) {
    if (c == '"' || c == '\\') o += '\\';
    o += c;
  }
  return o;
}

double pct(std::vector<double> v, double q) {  // linear interpolation between order statistics (numpy default)
  if (v.empty()) return NAN;
  std::sort(v.begin(), v.end());
  double pos = q / 100.0 * static_cast<double>(v.size() - 1);
  size_t lo = static_cast<size_t>(std::floor(pos)), hi = static_cast<size_t>(std::ceil(pos));
  return v[lo] + (v[hi] - v[lo]) * (pos - static_cast<double>(lo));
}

}  // namespace

int main(int argc, char** argv) {
  Args a;
  if (!parse(argc, argv, a)) {
    std::fprintf(stderr,
                 "usage: plasmolite_bench --model=<onnx> [--inputs=a.bin,b.bin] [--ep=cpu|xnnpack] [--threads=N] "
                 "[--warmup=10] [--runs=100] [--dump=<dir>]\n");
    return 2;
  }
  using clk = std::chrono::steady_clock;
  auto ms = [](clk::time_point t0, clk::time_point t1) {
    return std::chrono::duration<double, std::milli>(t1 - t0).count();
  };
  long rss_start = status_kb("VmRSS:");
  try {
    Ort::Env env(ORT_LOGGING_LEVEL_WARNING, "plasmolite_bench");
    Ort::SessionOptions so;
    so.SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL);
    so.SetIntraOpNumThreads(a.threads);
    so.SetInterOpNumThreads(1);
    if (a.ep == "xnnpack") {
      // XNNPACK runs its own thread pool; ORT's spinning threads would compete with it (ORT's own warning).
      so.AddConfigEntry("session.intra_op.allow_spinning", "0");
      so.AppendExecutionProvider("XNNPACK", {{"intra_op_num_threads", std::to_string(a.threads)}});
    }
    auto t0 = clk::now();
    Ort::Session sess(env, a.model.c_str(), so);
    double load_ms = ms(t0, clk::now());
    long rss_loaded = status_kb("VmRSS:");

    Ort::AllocatorWithDefaultOptions alloc;
    std::vector<std::string> in_s, out_s;
    for (size_t i = 0; i < sess.GetInputCount(); ++i) in_s.emplace_back(sess.GetInputNameAllocated(i, alloc).get());
    for (size_t i = 0; i < sess.GetOutputCount(); ++i) out_s.emplace_back(sess.GetOutputNameAllocated(i, alloc).get());
    if (in_s.size() != 1) {
      std::fprintf(stderr, "expected one input, model has %zu\n", in_s.size());
      return 3;
    }
    std::vector<const char*> in_names{in_s[0].c_str()}, out_names;
    for (auto& s : out_s) out_names.push_back(s.c_str());
    std::vector<int64_t> shape = sess.GetInputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape();
    size_t n = 1;
    for (int64_t d : shape) {
      if (d <= 0) {
        std::fprintf(stderr, "input shape must be static\n");
        return 3;
      }
      n *= static_cast<size_t>(d);
    }

    std::vector<std::vector<float>> data;
    bool synthetic = a.inputs.empty();
    if (synthetic) data.emplace_back(n, 0.5f);
    for (auto& p : a.inputs) {
      std::vector<float> v;
      if (!read_floats(p, n, v)) return 3;
      data.push_back(std::move(v));
    }
    Ort::MemoryInfo mi = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
    std::vector<Ort::Value> tensors;
    for (auto& v : data) {
      tensors.push_back(Ort::Value::CreateTensor<float>(mi, v.data(), v.size(), shape.data(), shape.size()));
    }
    Ort::RunOptions ro;
    auto run = [&](size_t i) {
      return sess.Run(ro, in_names.data(), &tensors[i % tensors.size()], 1, out_names.data(), out_names.size());
    };

    auto t1 = clk::now();
    run(0);
    double first_ms = ms(t1, clk::now());

    std::ostringstream outj;  // per input: sum and max of every output (a cheap cross-check of the dumps)
    outj.precision(10);
    outj << "[";
    for (size_t i = 0; i < tensors.size(); ++i) {
      std::vector<Ort::Value> o = run(i);
      outj << (i ? "," : "") << "{";
      for (size_t k = 0; k < o.size(); ++k) {
        auto info = o[k].GetTensorTypeAndShapeInfo();
        if (info.GetElementType() != ONNX_TENSOR_ELEMENT_DATA_TYPE_FLOAT) {
          std::fprintf(stderr, "output %s is not float32\n", out_s[k].c_str());
          return 3;
        }
        size_t m = info.GetElementCount();
        const float* p = o[k].GetTensorData<float>();
        double sum = 0.0, mx = -INFINITY;
        for (size_t j = 0; j < m; ++j) {
          sum += p[j];
          mx = std::max(mx, static_cast<double>(p[j]));
        }
        outj << (k ? "," : "") << "\"" << esc(out_s[k]) << "\":{\"n\":" << m << ",\"sum\":" << sum << ",\"max\":" << mx
             << "}";
        if (!a.dump.empty()) {
          std::string path = a.dump + "/out_" + std::to_string(i) + "_" + out_s[k] + ".bin";
          std::ofstream f(path, std::ios::binary);
          f.write(reinterpret_cast<const char*>(p), static_cast<std::streamsize>(m * sizeof(float)));
          if (!f) {
            std::fprintf(stderr, "cannot write %s\n", path.c_str());
            return 3;
          }
        }
      }
      outj << "}";
    }
    outj << "]";

    for (int w = 0; w < a.warmup; ++w) run(static_cast<size_t>(w));
    std::vector<double> lat;
    lat.reserve(static_cast<size_t>(a.runs));
    for (int r = 0; r < a.runs; ++r) {
      auto ts = clk::now();
      run(static_cast<size_t>(r));
      lat.push_back(ms(ts, clk::now()));
    }
    double mean = 0.0;
    for (double v : lat) mean += v;
    mean /= static_cast<double>(lat.size());

    std::ostringstream j;
    j.precision(6);
    j << "{\"model\":\"" << esc(a.model) << "\",\"ep\":\"" << a.ep << "\",\"threads\":" << a.threads
      << ",\"warmup\":" << a.warmup << ",\"runs\":" << a.runs << ",\"n_inputs\":" << tensors.size()
      << ",\"synthetic_input\":" << (synthetic ? "true" : "false")
      << ",\"ort_version\":\"" << OrtGetApiBase()->GetVersionString() << "\""
      << ",\"hardware_concurrency\":" << std::thread::hardware_concurrency() << ",\"input_shape\":[";
    for (size_t i = 0; i < shape.size(); ++i) j << (i ? "," : "") << shape[i];
    j << "],\"load_ms\":" << load_ms << ",\"first_ms\":" << first_ms << ",\"p50_ms\":" << pct(lat, 50)
      << ",\"p90_ms\":" << pct(lat, 90) << ",\"p95_ms\":" << pct(lat, 95) << ",\"mean_ms\":" << mean
      << ",\"min_ms\":" << *std::min_element(lat.begin(), lat.end())
      << ",\"max_ms\":" << *std::max_element(lat.begin(), lat.end()) << ",\"rss_start_kb\":" << rss_start
      << ",\"rss_loaded_kb\":" << rss_loaded << ",\"rss_end_kb\":" << status_kb("VmRSS:")
      << ",\"peak_rss_kb\":" << status_kb("VmHWM:") << ",\"outputs\":" << outj.str() << ",\"lat_ms\":[";
    for (size_t i = 0; i < lat.size(); ++i) j << (i ? "," : "") << lat[i];
    j << "]}";
    std::printf("PLASMOLITE_BENCH_JSON %s\n", j.str().c_str());
    return 0;
  } catch (const Ort::Exception& e) {
    std::fprintf(stderr, "onnxruntime error: %s\n", e.what());
    return 4;
  }
}
