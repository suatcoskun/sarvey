=======
History
=======


Future version (released soon)
------------------------------

* Create the background map and coordinates file each run of step 0.
* Improve speed of the interferogram network inversion by applying one pseudo-inverse to all points.
* Improve speed of step 4 densification (temporal unwrapping search, selection of points, waiting time).
* Avoid blocking BLAS threads in the parallel processes of the densification.
* Fix integer overflows for more than 32767 points or arcs, also in the progress bars with NumPy 2.

1.1.0 (2024-11-06)
------------------

* Use Scientific colour maps from Crameri.

1.0.0 (2024-08-12) Strawberry Pie
---------------------------------

* First release version on github.
* Change name of files for second-order points from coh* to p2_coh*.
* Check existence of intermediate results before continuing processing.
* Improve parameter names in config.
* Combine all general settings into one section in config.
* Allow adding user comments in config.json file.
* Improve documentation.
* Adapt CI from gitlab to github.
* Mask mean amplitude to avoid zero division warning in log10.
* Set logging level to debug for log file.
