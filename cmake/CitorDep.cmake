# CPM consumption of the standalone citor thread pool. Citor is header-only;
# the INTERFACE target it exposes is `citor::citor`. Pinned to a tagged
# upstream release so configures are reproducible across machines. The Conan
# recipe under packaging/conan requires the same citor version. SYSTEM keeps
# the warning flags of whoever builds with citor's headers from applying to
# them, as for the other dependencies.
cpmaddpackage(
    NAME citor
    GITHUB_REPOSITORY Lallapallooza/citor
    GIT_TAG v0.6.4
    SYSTEM YES
)
