/* -----------------------------------------------------------------
 * Programmer(s): Cody J. Balos @ LLNL
 * -----------------------------------------------------------------
 * SUNDIALS Copyright Start
 * Copyright (c) 2025-2026, Lawrence Livermore National Security,
 * University of Maryland Baltimore County, and the SUNDIALS contributors.
 * Copyright (c) 2013-2025, Lawrence Livermore National Security
 * and Southern Methodist University.
 * Copyright (c) 2002-2013, Lawrence Livermore National Security.
 * All rights reserved.
 *
 * See the top-level LICENSE and NOTICE files for details.
 *
 * SPDX-License-Identifier: BSD-3-Clause
 * SUNDIALS Copyright End
 * -----------------------------------------------------------------
 * Shared helpers for exposing N_Vector data to Python array backends.
 * -----------------------------------------------------------------*/

#ifndef SUNDIALS_NVECTOR_ARRAY_HELPERS_HPP
#define SUNDIALS_NVECTOR_ARRAY_HELPERS_HPP

#include "sundials4py.hpp"

#include <memory>
#include <mutex>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include <sundials/sundials_nvector.h>
#include <sundials/sundials_nvector.hpp>

namespace sundials4py {
namespace nvector_detail {

inline std::shared_ptr<std::remove_pointer_t<N_Vector>> wrap_nvector(N_Vector v)
{
  return sundials::experimental::our_make_shared<
    std::remove_pointer_t<N_Vector>, sundials::experimental::N_VectorDeleter>(v);
}

enum class ArrayDevice
{
  Cpu,
  Cuda
};

using NVectorDestroyFn = void (*)(N_Vector);

struct PythonArrayOwners
{
  nanobind::object host_array;
  nanobind::object device_array;
  NVectorDestroyFn destroy = nullptr;
};

struct ActiveViewCounts
{
  size_t host_views   = 0;
  size_t device_views = 0;
};

inline std::mutex& python_array_owners_mutex()
{
  // Intentionally process-lifetime so teardown after interpreter finalization
  // never touches a destroyed mutex.
  static auto* mutex = new std::mutex;
  return *mutex;
}

inline std::unordered_map<N_Vector, PythonArrayOwners>& python_array_owners()
{
  // Intentionally process-lifetime: destroying Python objects after interpreter
  // finalization is unsafe. Entries are still erased when each N_Vector dies.
  static auto* owners = new std::unordered_map<N_Vector, PythonArrayOwners>;
  return *owners;
}

inline std::unordered_map<N_Vector_ID, NVectorDestroyFn>&
original_nvdestroy_by_id()
{
  // Maps each hooked N_Vector_ID to its underlying backend destructor so
  // clones (which inherit v->ops->nvdestroy via N_VCopyOps) are freed cleanly.
  static auto* map = new std::unordered_map<N_Vector_ID, NVectorDestroyFn>;
  return *map;
}

inline std::mutex& active_views_mutex()
{
  static auto* mutex = new std::mutex;
  return *mutex;
}

inline std::unordered_map<N_Vector, ActiveViewCounts>& active_views()
{
  static auto* views = new std::unordered_map<N_Vector, ActiveViewCounts>;
  return *views;
}

inline bool has_active_host_views(N_Vector v)
{
  std::lock_guard<std::mutex> lock(active_views_mutex());
  auto& views = active_views();
  auto it     = views.find(v);
  return it != views.end() && it->second.host_views > 0;
}

inline bool has_active_device_views(N_Vector v)
{
  std::lock_guard<std::mutex> lock(active_views_mutex());
  auto& views = active_views();
  auto it     = views.find(v);
  return it != views.end() && it->second.device_views > 0;
}

struct ExportedViewGuard
{
  N_Vector v          = nullptr;
  PyObject* vec_owner = nullptr;
  bool is_device      = false;

  ExportedViewGuard(N_Vector vec, PyObject* owner, bool device)
    : v(vec), vec_owner(owner), is_device(device)
  {
    Py_XINCREF(vec_owner);
    std::lock_guard<std::mutex> lock(active_views_mutex());
    auto& counts = active_views()[v];
    if (is_device) { ++counts.device_views; }
    else { ++counts.host_views; }
  }

  ~ExportedViewGuard()
  {
    {
      std::lock_guard<std::mutex> lock(active_views_mutex());
      auto& views = active_views();
      auto it     = views.find(v);
      if (it != views.end())
      {
        auto& count = is_device ? it->second.device_views
                                : it->second.host_views;
        if (count > 0) { --count; }
        if (it->second.host_views == 0 && it->second.device_views == 0)
        {
          views.erase(it);
        }
      }
    }

    if (vec_owner && Py_IsInitialized())
    {
      nanobind::gil_scoped_acquire gil;
      Py_DECREF(vec_owner);
    }
  }

  ExportedViewGuard(const ExportedViewGuard&)            = delete;
  ExportedViewGuard& operator=(const ExportedViewGuard&) = delete;
};

inline nanobind::capsule make_view_owner_capsule(
  N_Vector v, bool is_device, nanobind::handle owner = nanobind::handle())
{
  nanobind::handle vec_owner = owner.is_valid() ? owner : nanobind::find(v);
  auto guard                 = std::make_unique<ExportedViewGuard>(
    v, vec_owner.is_valid() ? vec_owner.ptr() : nullptr, is_device);
  nanobind::capsule cap(
    guard.get(),
    [](void* p) noexcept { delete static_cast<ExportedViewGuard*>(p); });
  guard.release();
  return cap;
}

inline void destroy_nvector_with_python_arrays(N_Vector v)
{
  if (!v) { return; }

  NVectorDestroyFn destroy   = nullptr;
  PyObject* host_array_ptr   = nullptr;
  PyObject* device_array_ptr = nullptr;
  const bool has_vec_id      = (v->ops != nullptr && v->ops->nvgetvectorid != nullptr);
  const N_Vector_ID vec_id =
    has_vec_id ? N_VGetVectorID(v) : SUNDIALS_NVEC_CUSTOM;

  {
    std::lock_guard<std::mutex> lock(python_array_owners_mutex());
    auto& owners = python_array_owners();
    auto it      = owners.find(v);
    if (it != owners.end())
    {
      destroy          = it->second.destroy;
      host_array_ptr   = it->second.host_array.release().ptr();
      device_array_ptr = it->second.device_array.release().ptr();
      owners.erase(it);
    }
    if ((!destroy || destroy == destroy_nvector_with_python_arrays) &&
        has_vec_id)
    {
      auto& by_id = original_nvdestroy_by_id();
      auto id_it  = by_id.find(vec_id);
      if (id_it != by_id.end()) { destroy = id_it->second; }
    }
  }

  if (destroy && destroy != destroy_nvector_with_python_arrays) { destroy(v); }

  // Release Python references only while the interpreter is alive, holding the
  // GIL, and after SUNDIALS has finished destroying its non-owning wrappers.
  if ((host_array_ptr || device_array_ptr) && Py_IsInitialized())
  {
    nanobind::gil_scoped_acquire gil;
    Py_XDECREF(host_array_ptr);
    Py_XDECREF(device_array_ptr);
  }
}

inline void prepare_python_array_owners(N_Vector v)
{
  if (!v || !v->ops) { return; }

  const bool has_vec_id = (v->ops->nvgetvectorid != nullptr);
  const N_Vector_ID vec_id =
    has_vec_id ? N_VGetVectorID(v) : SUNDIALS_NVEC_CUSTOM;

  std::lock_guard<std::mutex> lock(python_array_owners_mutex());
  NVectorDestroyFn current_destroy = v->ops->nvdestroy;
  if (current_destroy &&
      current_destroy != destroy_nvector_with_python_arrays && has_vec_id)
  {
    original_nvdestroy_by_id()[vec_id] = current_destroy;
  }

  auto& owners        = python_array_owners();
  auto [it, inserted] = owners.try_emplace(v);
  if (inserted)
  {
    if (current_destroy &&
        current_destroy != destroy_nvector_with_python_arrays)
    {
      it->second.destroy = current_destroy;
    }
    else if (has_vec_id)
    {
      auto& by_id = original_nvdestroy_by_id();
      auto id_it  = by_id.find(vec_id);
      if (id_it != by_id.end()) { it->second.destroy = id_it->second; }
    }
    v->ops->nvdestroy = destroy_nvector_with_python_arrays;
  }
}

inline void retain_python_host_array(N_Vector v, nanobind::object array)
{
  // Post-construction zero-copy replacement cannot use return-value keep_alive;
  // retain the JAX Ref here to prevent early free without affecting hot paths.
  prepare_python_array_owners(v);
  nanobind::object previous;
  {
    std::lock_guard<std::mutex> lock(python_array_owners_mutex());
    auto& slot = python_array_owners()[v].host_array;
    previous   = std::move(slot);
    slot       = std::move(array);
  }
}

inline void retain_python_device_array(N_Vector v, nanobind::object array)
{
  prepare_python_array_owners(v);
  nanobind::object previous;
  {
    std::lock_guard<std::mutex> lock(python_array_owners_mutex());
    auto& slot = python_array_owners()[v].device_array;
    previous   = std::move(slot);
    slot       = std::move(array);
  }
}

inline void retain_python_managed_array(N_Vector v, ArrayDevice device,
                                        nanobind::object array)
{
  prepare_python_array_owners(v);
  nanobind::object previous_host;
  nanobind::object previous_device;
  {
    std::lock_guard<std::mutex> lock(python_array_owners_mutex());
    auto& entry     = python_array_owners()[v];
    previous_host   = std::move(entry.host_array);
    previous_device = std::move(entry.device_array);
    if (device == ArrayDevice::Cpu) { entry.host_array = std::move(array); }
    else { entry.device_array = std::move(array); }
  }
}

inline void require_non_negative_count(sunindextype count, const char* name)
{
  if (count < 0)
  {
    throw nanobind::value_error(
      (std::string(name) + " must be non-negative").c_str());
  }
}

inline void require_size_at_least(size_t actual, size_t required,
                                  const char* container_name,
                                  const char* count_name)
{
  if (actual < required)
  {
    throw nanobind::value_error((std::string(container_name) +
                                 " must have at least " + count_name +
                                 " elements")
                                  .c_str());
  }
}

inline void require_nvector_non_null(N_Vector v, const char* name)
{
  if (!v)
  {
    throw nanobind::value_error((std::string(name) + " must not be None").c_str());
  }
}

inline void require_nvector_list(const std::vector<N_Vector>& vecs, size_t count,
                                 const char* container_name,
                                 const char* count_name)
{
  require_size_at_least(vecs.size(), count, container_name, count_name);
  for (size_t i = 0; i < count; ++i)
  {
    if (!vecs[i])
    {
      throw nanobind::value_error(
        (std::string(container_name) + " must not contain None").c_str());
    }
  }
}

inline void require_nvector_2d(const std::vector<std::vector<N_Vector>>& rows,
                               size_t nsum, size_t nvec,
                               const char* container_name)
{
  require_size_at_least(rows.size(), nsum, container_name, "nsum");
  for (size_t s = 0; s < nsum; ++s)
  {
    require_size_at_least(rows[s].size(), nvec, container_name, "nvec");
    for (size_t v = 0; v < nvec; ++v)
    {
      if (!rows[s][v])
      {
        throw nanobind::value_error(
          (std::string(container_name) + " must not contain None").c_str());
      }
    }
  }
}

inline bool object_is_none(nanobind::object obj)
{
  return obj.ptr() == Py_None;
}

inline bool is_jax_object(nanobind::handle obj)
{
  auto module = nanobind::cast<std::string>(obj.type().attr("__module__"));
  return module == "jax" || module.rfind("jax.", 0) == 0 ||
         module == "jaxlib" || module.rfind("jaxlib.", 0) == 0;
}

inline bool is_jax_ref(nanobind::handle obj)
{
  if (!is_jax_object(obj)) { return false; }
  auto jax = nanobind::module_::import_("jax");
  return nanobind::isinstance(obj, jax.attr("ref").attr("Ref"));
}

inline bool is_jax_array(nanobind::handle obj)
{
  // Some JAX versions make Ref satisfy the Array predicate. Refs have
  // different ownership and mutability semantics, so keep them separate.
  if (!is_jax_object(obj) || is_jax_ref(obj)) { return false; }
  auto jax = nanobind::module_::import_("jax");
  return nanobind::isinstance(obj, jax.attr("Array"));
}

inline std::string read_optional_string(nanobind::object value)
{
  if (object_is_none(value)) { return ""; }
  try
  {
    return nanobind::cast<std::string>(value);
  }
  catch (const nanobind::cast_error&)
  {
    throw sundials4py::error_returned("Expected a string or None");
  }
}

inline bool is_cuda_nvector(N_Vector v)
{
  return N_VGetVectorID(v) == SUNDIALS_NVEC_CUDA;
}

inline ArrayDevice parse_device(nanobind::object device, N_Vector v)
{
  auto value = read_optional_string(device);
  if (value.empty())
  {
    return is_cuda_nvector(v) ? ArrayDevice::Cuda : ArrayDevice::Cpu;
  }
  if (value == "cpu" || value == "host") { return ArrayDevice::Cpu; }
  if (value == "cuda") { return ArrayDevice::Cuda; }

  throw sundials4py::error_returned(
    "device must be 'cpu', 'host', 'cuda', or None");
}

inline sundials4py::ScalarArray1d host_array(N_Vector v)
{
  auto ptr = N_VGetArrayPointer(v);
  if (!ptr)
  {
    throw sundials4py::error_returned("Failed to get array pointer");
  }
  auto owner = make_view_owner_capsule(v, /*is_device=*/false);
  size_t shape[1]{static_cast<size_t>(N_VGetLength(v))};
  return sundials4py::ScalarArray1d(ptr, 1, shape, owner);
}

template<typename GetNumpyArray, typename GetJaxArray, typename GetCupyArray,
         typename GetTorchTensor>
inline void bind_nvector_array_accessors(nanobind::module_& m,
                                         GetNumpyArray get_numpy_array,
                                         GetJaxArray get_jax_array,
                                         GetCupyArray get_cupy_array,
                                         GetTorchTensor get_torch_tensor)
{
  m.def("N_VGetNumpyArray", get_numpy_array, nanobind::arg("v"),
        "Return a NumPy view of an N_Vector's host data.\n\n"
        "The returned one-dimensional array shares storage with the N_Vector, "
        "so modifying the array modifies the vector. This function is not "
        "supported for CUDA N_Vectors; use a backend-specific CUDA accessor "
        "instead.");

  m.def("N_VGetJaxArray", get_jax_array, nanobind::arg("v"),
        "Return a JAX array view of an N_Vector's data.\n\n"
        "The returned array uses the N_Vector's native device and shares "
        "storage with the N_Vector. Use an explicit JAX or NumPy conversion "
        "when a host array is needed. JAX arrays are immutable; use "
        "N_VSetJaxArray to copy values into an N_Vector or to attach mutable "
        "JAX Ref storage.");

  m.def("N_VGetCupyArray", get_cupy_array, nanobind::arg("v"),
        "Return a CuPy view of a CUDA N_Vector's device data.\n\n"
        "This function requires a CUDA N_Vector and a CUDA-enabled "
        "sundials4py build. The returned array shares device storage with "
        "the N_Vector.");

  m.def("N_VGetTorchTensor", get_torch_tensor, nanobind::arg("v"),
        "Return a PyTorch tensor view of an N_Vector's data.\n\n"
        "The returned tensor uses the N_Vector's native device and shares "
        "storage with the N_Vector. Call .cpu() or another PyTorch transfer "
        "operation explicitly when a host copy is needed.");
}

template<typename Array>
inline void require_vector_length(sunindextype vec_length, const Array& array,
                                  const char* array_name = "Array")
{
  if (vec_length < 0 || array.shape(0) != static_cast<size_t>(vec_length))
  {
    throw sundials4py::error_returned(std::string(array_name) +
                                      " shape does not match vector length");
  }
}

inline void require_vector_length(sunindextype vec_length, nanobind::object array,
                                  const char* array_name = "Device array")
{
  if (vec_length < 0)
  {
    throw sundials4py::error_returned(std::string(array_name) +
                                      " shape does not match vector length");
  }
  if (!PyObject_HasAttrString(array.ptr(), "shape"))
  {
    throw sundials4py::error_returned(std::string(array_name) +
                                      " does not have a shape");
  }

  auto shape = nanobind::cast<nanobind::tuple>(array.attr("shape"));
  if (shape.size() != 1 ||
      nanobind::cast<size_t>(shape[0]) != static_cast<size_t>(vec_length))
  {
    throw sundials4py::error_returned(std::string(array_name) +
                                      " shape does not match vector length");
  }
}

inline void require_scalar_dtype(nanobind::object array)
{
  if (!PyObject_HasAttrString(array.ptr(), "dtype"))
  {
    throw sundials4py::error_returned("Array does not have a dtype");
  }

  auto dtype = array.attr("dtype");
#if defined(SUNDIALS_SCALAR_TYPE_COMPLEX)
  constexpr char expected_kind = 'c';
#else
  constexpr char expected_kind = 'f';
#endif
  auto kind = nanobind::cast<std::string>(dtype.attr("kind"));
  if (kind.size() != 1 || kind[0] != expected_kind ||
      nanobind::cast<size_t>(dtype.attr("itemsize")) != sizeof(sunscalartype))
  {
    throw sundials4py::error_returned(
      "Array dtype does not match the SUNDIALS scalar type");
  }
}

#ifdef SUNDIALS_NVECTOR_CUDA
void replace_cuda_array_pointer(N_Vector v, sunscalartype* ptr,
                                ArrayDevice device, nanobind::object owner);
void copy_to_cuda_array_pointer(N_Vector v, const sunscalartype* ptr,
                                ArrayDevice source_device);
#endif // SUNDIALS_NVECTOR_CUDA

} // namespace nvector_detail
} // namespace sundials4py

#endif // SUNDIALS_NVECTOR_ARRAY_HELPERS_HPP
