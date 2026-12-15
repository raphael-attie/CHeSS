# CHeSS: Coronal Hole Semantic Segmentation

## Deep Learning applied to semantic segmentation of solar coronal hole

![Coronal hole and Active Regions viewed by the HEK](images/2018_04_07_00_36_12_AIA_193.png)

### Project description

This project is an attempt at applying U-Net-based architectures for the detection and segmentation of coronal holes (CHs). 
The training set is created from the Heliophysics Knowledge Based (HEK) using the results of the [SPOCA algorithm](https://www.aanda.org/articles/aa/abs/2014/01/aa21243-13/aa21243-13.html).
Human intervention intervienes on top of the SPOCA results to refine the boundaries according to the accepted phenomenology that defines CHs. 
Therefore, our Deep Learning architecture is not learning directly from the SPOCA results, but from an augmented training set that is closer to the ground truth. 
This minimizes the risk of learning biases inherent to the SPOCA algorithm.

The graph below illustrates one of our UNet architectures: 

![UNet Graph](images/U-Net_graph_same.png)

### Project updates

This project is being updated to use PyTorch, and until the Main branch is updated, it uses a deprecated version of Tensorflow the python wrapper of the Helioviewer API, hvpy at https://hvpy.readthedocs.io/en/latest/
Additionally, download helper function will be added to download SPOCA masks using SunPy (https://sunpy.org/) for testing purposes. 
Currently, the SPOCA masks are downloaded via Sunpy according the example at https://docs.sunpy.org/en/stable/generated/gallery/plotting/overplot_hek_polygon.html


## Authors: 
- Dr. Raphael Attie @ NASA/GSFC & George Mason University
- Dr. Michael Kirk @ NASA/GSFC


