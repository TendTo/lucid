load("@depend_on_what_you_use//dwyu/cc:defs.bzl", "dwyu_cc_aspect_factory")

dwyu = dwyu_cc_aspect_factory(analysis_optimizes_impl_deps = True, recursive = True, skip_external_targets = True, ignored_includes = Label("//tools:ignore_includes.json"))
