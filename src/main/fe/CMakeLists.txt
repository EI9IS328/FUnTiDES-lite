if(COMPILE_SEM)

  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

  add_executable(semproxy
    src/main.cc
    src/sem_proxy.cc
  )
  add_executable(render_slice_ppm src/render_slice_ppm.cc)
  target_include_directories(render_slice_ppm PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
  target_compile_features(render_slice_ppm PRIVATE cxx_std_17)

  target_include_directories(semproxy
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/include
      ${CMAKE_SOURCE_DIR}/external/cxxopts
  )

  target_link_libraries(semproxy
    PRIVATE
      discretization
      proxy_solver
      proxy_model_builder_cartesian
      proxy_model_struct
      proxy_model_unstruct
      proxy_utils
      ${STDCXXFS_LIB}
  )

install(TARGETS semproxy render_slice_ppm
        RUNTIME DESTINATION bin)

endif()
