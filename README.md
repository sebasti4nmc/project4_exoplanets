# project4_exoplanets

In exo.py, we loaded our data and then constructed our G matrix for further analysis.
The exo.py file was used to create the "Radial velocity of target star" plot in the plot_data.py file.
Following that, we used lst_sq.py to call exo.py to compute our least squares analysis and then make our "Amplitude spectrum of radial velocity" plot.
In project_4.py, we made the bulk of our functions to perform each part of the project outline. This file contains the calculation of the condition number, ridge regression, gradient descent, lasso methods, and a plot for loss from the gradient descent method.
These steps are repeated in Project_4ETHAN.py, but with the additional steps of finding the masses of the planets from the amplitudes and calculating the periods.
For convenience, our figures were collected in the "figures" folder.
