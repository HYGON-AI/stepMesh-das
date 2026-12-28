/**
 *  Copyright (c) 2015 by Contributors
 *  Modifications Copyright (C) by StepAI Contributors. 2025.
 * @file   network_utils.h
 * @brief  network utilities
 */

// Copyright (c) 2026 Hygon Information Technology Co., Ltd.
// SPDX-License-Identifier: Apache-2.0
// Modified by Hygon Information Technology Co., Ltd., 2026.

#ifndef NETWORK_UTILS_H_
#define NETWORK_UTILS_H_
#include <unistd.h>
#ifdef _MSC_VER
#include <iphlpapi.h>
#include <tchar.h>
#include <windows.h>
#include <winsock2.h>
#undef interface
#else
#include <arpa/inet.h>
#include <ifaddrs.h>
#include <net/if.h>
#include <netinet/in.h>
#endif
#include <array>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>
#ifdef DMLC_USE_RDMA
#include <rdma/rdma_cma.h>
#endif
#ifdef DMLC_USE_CUDA
#include <cuda_runtime.h>
#endif
#ifdef DMLC_USE_ROCM
#include <hip/hip_runtime.h>
#include <hip/hip_runtime_api.h>
#endif

#include "ps/internal/postoffice.h"
#include "ps/internal/utils.h"

namespace ps {

#ifdef DMLC_USE_RDMA
class NetDev {
 public:
  NetDev(struct ibv_context* context, int dev_id, struct ibv_device* dev,
         int port_id, struct ibv_port_attr port);
  ~NetDev();

  /**
   * Get best gid index
   * @return gid index
   */
  int get_best_gid_index();

  int get_best_gid(ibv_gid* gid, int* gid_idx);

  int get_port();

  int get_link();

  std::string get_name();

  char* get_pci_path();

  std::string get_ip();

  std::string get_interface_name();

  int read_pci_path();

 private:
  std::string dev_name_;
  ibv_context* context_ = nullptr;  // Borrowed from the device enumeration loop.

  int dev_id_;
  uint8_t port_;
  uint8_t link_;
  char* pci_path_;
  int real_port_;
  int max_qp_num_;
  int gid_tbl_len_;

  int gid_idx_ = -1;
  ibv_gid gid_;
};
#endif

/**
 * \brief return the IP address for given interface eth0, eth1, ...
 */
static inline void GetIP(const std::string& interface, std::string* ip) {
#ifdef _MSC_VER
  typedef std::basic_string<TCHAR> tstring;
  // Try to get the Adapters-info table, so we can given useful names to the IP
  // addresses we are returning.  Gotta call GetAdaptersInfo() up to 5 times to
  // handle the potential race condition between the size-query call and the
  // get-data call. I love a well-designed API :^P
  IP_ADAPTER_INFO* pAdapterInfo = NULL;
  {
    ULONG bufLen = 0;
    for (int i = 0; i < 5; i++) {
      DWORD apRet = GetAdaptersInfo(pAdapterInfo, &bufLen);
      if (apRet == ERROR_BUFFER_OVERFLOW) {
        free(pAdapterInfo);  // in case we had previously allocated it
        pAdapterInfo = static_cast<IP_ADAPTER_INFO*>(malloc(bufLen));
      } else if (apRet == ERROR_SUCCESS) {
        break;
      } else {
        free(pAdapterInfo);
        pAdapterInfo = NULL;
        break;
      }
    }
  }
  if (pAdapterInfo) {
    tstring keybase =
        _T(
        "SYSTEM\\CurrentControlSet\\Control\\Network\\{4D36E972-E325-11CE-BFC1-08002BE10318}\\");  // NOLINT
    tstring connection = _T("\\Connection");

    IP_ADAPTER_INFO* curpAdapterInfo = pAdapterInfo;
    while (curpAdapterInfo) {
      HKEY hKEY;
      std::string AdapterName = curpAdapterInfo->AdapterName;
      // GUID only ascii
      tstring key_set = keybase +
                        tstring(AdapterName.begin(), AdapterName.end()) +
                        connection;
      LPCTSTR data_Set = key_set.c_str();
      LPCTSTR dwValue = NULL;
      if (ERROR_SUCCESS ==
          ::RegOpenKeyEx(HKEY_LOCAL_MACHINE, data_Set, 0, KEY_READ, &hKEY)) {
        DWORD dwSize = 0;
        DWORD dwType = REG_SZ;
        if (ERROR_SUCCESS == ::RegQueryValueEx(hKEY, _T("Name"), 0, &dwType,
                                               (LPBYTE)dwValue, &dwSize)) {
          dwValue = new TCHAR[dwSize];
          if (ERROR_SUCCESS == ::RegQueryValueEx(hKEY, _T("Name"), 0, &dwType,
                                                 (LPBYTE)dwValue, &dwSize)) {
            // interface name must only ascii
            tstring tstr = dwValue;
            std::string s(tstr.begin(), tstr.end());
            if (s == interface) {
              *ip = curpAdapterInfo->IpAddressList.IpAddress.String;
              break;
            }
          }
        }
        ::RegCloseKey(hKEY);
      }
      curpAdapterInfo = curpAdapterInfo->Next;
    }
    free(pAdapterInfo);
  }
#else
  struct ifaddrs* ifAddrStruct = NULL;
  struct ifaddrs* ifa = NULL;
  void* tmpAddrPtr = NULL;

  getifaddrs(&ifAddrStruct);
  for (ifa = ifAddrStruct; ifa != NULL; ifa = ifa->ifa_next) {
    if (ifa->ifa_addr == NULL) continue;
    if (ifa->ifa_addr->sa_family == AF_INET) {
      // is a valid IP4 Address
      tmpAddrPtr =
          &(reinterpret_cast<struct sockaddr_in*>(ifa->ifa_addr))->sin_addr;
      char addressBuffer[INET_ADDRSTRLEN];
      inet_ntop(AF_INET, tmpAddrPtr, addressBuffer, INET_ADDRSTRLEN);
      if (strncmp(ifa->ifa_name, interface.c_str(), interface.size()) == 0) {
        *ip = addressBuffer;
        break;
      }
    }
  }
  if (ifAddrStruct != NULL) freeifaddrs(ifAddrStruct);
#endif
}

/**
 * \brief return the IP address and Interface the first interface which is not
 * loopback
 *
 * only support IPv4
 */
static inline void GetAvailableInterfaceAndIP(std::string* interface,
                                              std::string* ip) {
#ifdef _MSC_VER
  typedef std::basic_string<TCHAR> tstring;
  IP_ADAPTER_INFO* pAdapterInfo = NULL;
  {
    ULONG bufLen = 0;
    for (int i = 0; i < 5; i++) {
      DWORD apRet = GetAdaptersInfo(pAdapterInfo, &bufLen);
      if (apRet == ERROR_BUFFER_OVERFLOW) {
        free(pAdapterInfo);  // in case we had previously allocated it
        pAdapterInfo = static_cast<IP_ADAPTER_INFO*>(malloc(bufLen));
      } else if (apRet == ERROR_SUCCESS) {
        break;
      } else {
        free(pAdapterInfo);
        pAdapterInfo = NULL;
        break;
      }
    }
  }
  if (pAdapterInfo) {
    tstring keybase =
        _T(
        "SYSTEM\\CurrentControlSet\\Control\\Network\\{4D36E972-E325-11CE-BFC1-08002BE10318}\\");  // NOLINT
    tstring connection = _T("\\Connection");

    IP_ADAPTER_INFO* curpAdapterInfo = pAdapterInfo;
    HKEY hKEY = NULL;
    while (curpAdapterInfo) {
      std::string curip(curpAdapterInfo->IpAddressList.IpAddress.String);
      if (curip == "127.0.0.1") {
        curpAdapterInfo = curpAdapterInfo->Next;
        continue;
      }
      if (curip == "0.0.0.0") {
        curpAdapterInfo = curpAdapterInfo->Next;
        continue;
      }

      std::string AdapterName = curpAdapterInfo->AdapterName;
      // GUID only ascii
      tstring key_set = keybase +
                        tstring(AdapterName.begin(), AdapterName.end()) +
                        connection;
      LPCTSTR data_Set = key_set.c_str();
      LPCTSTR dwValue = NULL;
      if (ERROR_SUCCESS ==
          ::RegOpenKeyEx(HKEY_LOCAL_MACHINE, data_Set, 0, KEY_READ, &hKEY)) {
        DWORD dwSize = 0;
        DWORD dwType = REG_SZ;
        if (ERROR_SUCCESS == ::RegQueryValueEx(hKEY, _T("Name"), 0, &dwType,
                                               (LPBYTE)dwValue, &dwSize)) {
          dwValue = new TCHAR[dwSize];
          if (ERROR_SUCCESS == ::RegQueryValueEx(hKEY, _T("Name"), 0, &dwType,
                                                 (LPBYTE)dwValue, &dwSize)) {
            // interface name must only ascii
            tstring tstr = dwValue;
            std::string s(tstr.begin(), tstr.end());

            *interface = s;
            *ip = curip;
            break;
          }
        }
        ::RegCloseKey(hKEY);
        hKEY = NULL;
      }
      curpAdapterInfo = curpAdapterInfo->Next;
    }
    if (hKEY != NULL) {
      ::RegCloseKey(hKEY);
    }
    free(pAdapterInfo);
  }
#else
  struct ifaddrs* ifAddrStruct = nullptr;
  struct ifaddrs* ifa = nullptr;

  interface->clear();
  ip->clear();
  getifaddrs(&ifAddrStruct);
  for (ifa = ifAddrStruct; ifa != nullptr; ifa = ifa->ifa_next) {
    if (nullptr == ifa->ifa_addr) continue;

    if (AF_INET == ifa->ifa_addr->sa_family &&
        0 == (ifa->ifa_flags & IFF_LOOPBACK)) {
      char address_buffer[INET_ADDRSTRLEN];
      void* sin_addr_ptr =
          &(reinterpret_cast<struct sockaddr_in*>(ifa->ifa_addr))->sin_addr;
      inet_ntop(AF_INET, sin_addr_ptr, address_buffer, INET_ADDRSTRLEN);

      *ip = address_buffer;
      *interface = ifa->ifa_name;

      break;
    }
  }
  if (nullptr != ifAddrStruct) freeifaddrs(ifAddrStruct);
  return;
#endif
}

/**
 * \brief return an available port on local machine
 *
 * only support IPv4
 * \return 0 on failure
 */
static inline int GetAvailablePort(int num_ports, std::array<int, 32>* ports) {
  int socks[32];
  int num_available_ports = 0;
  for (int i = 0; i < num_ports; ++i) {
    struct sockaddr_in addr;
    addr.sin_port =
        htons(0);  // have system pick up a random port available for me
    addr.sin_family = AF_INET;                 // IPV4
    addr.sin_addr.s_addr = htonl(INADDR_ANY);  // set our addr to any interface
    int sock = socket(AF_INET, SOCK_STREAM, 0);
    if (0 != bind(sock, (struct sockaddr*)&addr, sizeof(struct sockaddr_in))) {
      perror("bind():");
      return 0;
    }
#ifdef _MSC_VER
    int addr_len = sizeof(struct sockaddr_in);
#else
    socklen_t addr_len = sizeof(struct sockaddr_in);
#endif

    if (0 != getsockname(sock, (struct sockaddr*)&addr, &addr_len)) {
      perror("getsockname():");
      return 0;
    }

    int ret_port = ntohs(addr.sin_port);
    ports->at(i) = ret_port;
    socks[i] = sock;
    num_available_ports += 1;
  }
  for (int i = 0; i < num_available_ports; ++i) {
    int sock = socks[i];
#ifdef _MSC_VER
    closesocket(sock);
#else
    close(sock);
#endif
  }
  return num_available_ports;
}

/** Return the active IPv4 RDMA interface closest to the current GPU. */
static inline int GetInterfaceAndIPByCurrentGpu(std::string* interface,
                                                std::string* ip, int* gpu) {
  interface->clear();
  ip->clear();
  *gpu = -1;

#if defined(DMLC_USE_RDMA) && (defined(DMLC_USE_CUDA) || defined(DMLC_USE_ROCM))
  char bus_id[32] = {};
#ifdef DMLC_USE_ROCM
  if (hipGetDevice(gpu) != hipSuccess ||
      hipDeviceGetPCIBusId(bus_id, sizeof(bus_id), *gpu) != hipSuccess) {
    return 0;
  }
#else
  if (cudaGetDevice(gpu) != cudaSuccess ||
      cudaDeviceGetPCIBusId(bus_id, sizeof(bus_id), *gpu) != cudaSuccess) {
    return 0;
  }
#endif
  // The runtime returns the physical BDF even with HIP_VISIBLE_DEVICES set.
  for (char& c : bus_id) c = std::tolower(static_cast<unsigned char>(c));
  std::string pci_path = std::string("/sys/bus/pci/devices/") + bus_id;
  std::unique_ptr<char, decltype(&free)> path(
      realpath(pci_path.c_str(), nullptr), &free);
  if (!path) return 0;

  int num_devices = 0;
  std::unique_ptr<ibv_device*, decltype(&ibv_free_device_list)> devices(
      ibv_get_device_list(&num_devices), &ibv_free_device_list);
  if (!devices) return 0;

  size_t best_prefix = 0;
  for (int d = 0; d < num_devices; ++d) {
    auto* device = devices.get()[d];
    std::unique_ptr<ibv_context, decltype(&ibv_close_device)> context(
        ibv_open_device(device), &ibv_close_device);
    ibv_device_attr attr = {};
    if (!context || ibv_query_device(context.get(), &attr) != 0) continue;

    for (int port = 1; port <= attr.phys_port_cnt; ++port) {
      ibv_port_attr port_attr = {};
      if (ibv_query_port(context.get(), port, &port_attr) != 0 ||
          port_attr.state != IBV_PORT_ACTIVE ||
          (port_attr.link_layer != IBV_LINK_LAYER_INFINIBAND &&
           port_attr.link_layer != IBV_LINK_LAYER_ETHERNET)) {
        continue;
      }
      NetDev dev(context.get(), d, device, port, port_attr);
      const char* nic_path = dev.get_pci_path();
      if (!nic_path || dev.get_best_gid_index() < 0) continue;

      // Compare complete PCI components, not matching digits of a bus ID.
      size_t prefix = 0;
      for (size_t i = 0; nic_path[i] && nic_path[i] == path.get()[i]; ++i) {
        if (nic_path[i] == '/') prefix = i + 1;
      }
      if (!interface->empty() && prefix <= best_prefix) continue;
      auto name = dev.get_interface_name();
      if (name.empty()) continue;
      best_prefix = prefix;
      *interface = name;
      *ip = dev.get_ip();
    }
  }
  return !interface->empty();
#else
  return 0;
#endif
}

}  // namespace ps
#endif  // NETWORK_UTILS_H_
