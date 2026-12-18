API reference
=============

The main functions are available from the top-level package, ``import
ashdisperse as ad``; the others are in their modules, as listed below.

Parameters
----------

.. autofunction:: ashdisperse.load_parameters
.. autofunction:: ashdisperse.save_parameters
.. autofunction:: ashdisperse.update_parameters
.. autofunction:: ashdisperse.copy_parameters
.. autofunction:: ashdisperse.set_grain_distribution
.. autofunction:: ashdisperse.set_parameters

Met data
--------

.. autofunction:: ashdisperse.set_met
.. autofunction:: ashdisperse.load_met
.. autofunction:: ashdisperse.save_met
.. autofunction:: ashdisperse.wind_plot

.. autoclass:: ashdisperse.met.ERA5
   :members: download, extract
.. autoclass:: ashdisperse.met.GFSForecast
   :members: download, extract
.. autoclass:: ashdisperse.met.GFSArchive
   :members: download, extract, url, byte_ranges, cycle_for
.. autoclass:: ashdisperse.met.NetcdfMet
   :members: load, download, extract
.. autofunction:: ashdisperse.met.read_profile
.. autofunction:: ashdisperse.met.read_wyoming_radiosonde
.. autofunction:: ashdisperse.met.read_wyoming_legacy_radiosonde
.. autoclass:: ashdisperse.met.MetRepo
   :members: times, sample, retrieve, add_season
.. autofunction:: ashdisperse.met.load_met_from_repodf
.. autofunction:: ashdisperse.met.repository.plot_windroses
.. automodule:: ashdisperse.met.diffusivity
   :members: surface_layer_from_netcdf, boundary_layer_K, local_K, Kappa_v_model_table

Solving
-------

.. autofunction:: ashdisperse.run
.. autofunction:: ashdisperse.solve
.. autofunction:: ashdisperse.refine
.. autofunction:: ashdisperse.resolve_load
.. autoclass:: ashdisperse.LoadResolution
.. autofunction:: ashdisperse.grain_cutoff
.. autoclass:: ashdisperse.AshDisperseWarning
.. autoclass:: ashdisperse.GrainResolutionWarning
.. autoclass:: ashdisperse.SolverConvergenceWarning
.. autoclass:: ashdisperse.ResolutionLimitWarning
.. autoclass:: ashdisperse.WrapAroundWarning
.. autoclass:: ashdisperse.UnresolvedLevelWarning

Area of interest
----------------

With ``[solver] interest_extent`` or ``interest_radius``, only the emission
whose ash lands in the area of interest is modelled (``ashdisperse.interest``).

.. autofunction:: ashdisperse.interest.emission_bands
.. autofunction:: ashdisperse.interest.cut_fraction
.. autofunction:: ashdisperse.interest.estimate_dispersal_distance
.. autofunction:: ashdisperse.interest.advected_settling_trajectories

Results
-------

.. autoclass:: ashdisperse.AshDisperseResult
   :members: plot, plot_heights, plot_isosurface, plot_spectrum, values_at, field, contours,
             to_geotiff, to_geopackage, to_netcdf, from_netcdf, change_MER, change_duration,
             change_grain_proportions, converged, unconverged_modes, webmap
.. autofunction:: ashdisperse.load_result

Rasters and ensembles
---------------------

.. automodule:: ashdisperse.raster
   :members: raster, write_raster, load_raster, combine_rasters, exceedance, load_at_probability,
             raster_box, raster_axes, raster_load

Maps
----

.. autofunction:: ashdisperse.plot_map
.. autofunction:: ashdisperse.write_geotiff
.. autofunction:: ashdisperse.write_geopackage
.. autofunction:: ashdisperse.utm_epsg

Configuration
-------------

.. automodule:: ashdisperse.config
   :members: set_num_threads, get_num_threads, set_default_threads, set_threading_layer,
             get_threading_layer
