# Results for 100 cities

[Back to the README](../README.md)

An earlier run of the pipeline, with its standard figures. The results of the paper, from a much larger sample, are in the [README](../README.md#figures). Every figure is clickable and opens its interactive version.

![Cities in the run](images/cities_world_map.png)
*Cities in the run (red dots) and the countries they are in.*

The figures below come from a run over the **100 cities with the most footage**, each analysed until **100 crossings** were counted (`n_cities: 100`, `target_crossings_per_city: 100`, `max_footage_hours_per_city: 100`, `vehicles_analyse: [0]`, `crossing_rule: road_crossing`, `segmentation_is_primary: true`). Each city's footage was taken in its fixed random order (`footage_sampling_seed: 42`), with the detection files fetched from the file server as needed (`fetch_detections_on_demand`). The run used 1,299 hours of footage (a median of 9.5 hours per city) and counted 11,101 crossings with the rule that is 100% precise on every hand-reviewed video (see [Manual verification of crossings](crossing_review.md)). 95 cities reached 100 crossings. Ninh Binh (99) and Anchorage (83) ran out of footage or reached the 100-hour cap, while Oldenburg (14), Townsville (9) and Seattle (0) have little or no car footage with detections on the file server: they rank among the top 100 by total footage, which also counts other vehicle types and footage that was never run through YOLO. Every run writes its figures to `figures/` as interactive HTML and, with `save_images` enabled, as PNG and EPS; click any HTML file for hover details.

## Crossing speed and initiation time

[![Distribution of crossing speed](../figures/pipeline/hist_speed.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/hist_speed.html)
*Crossing speed of every counted crossing with a reliable speed, in m/s (median 1.34 m/s, mean 1.34 m/s). The violin above the histogram shows the same distribution. Speeds are the road-restricted estimate from the Waymo-calibrated speed model; on Waymo they are off by 0.12 m/s on average (see [Waymo calibration](speed_calibration.md)).*

[![Distribution of crossing speed within the speed limits](../figures/pipeline/hist_speed_filtered.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/hist_speed_filtered.html)
*The same distribution restricted to `min_speed_limit` to `max_speed_limit` (0.3 to 3.5 m/s), the range used for every average: median 1.35 m/s, mean 1.34 m/s. Almost no crossing falls outside it.*

[![Distribution of crossing initiation time](../figures/pipeline/hist_time.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/hist_time.html)
*Crossing initiation time: how long a pedestrian waits at the kerb before stepping onto the road (median 1.67 s, mean 2.29 s). It is only measured for pedestrians seen standing at the kerb before they cross; most step onto the road without stopping, or are already on it when first seen.*

[![Distribution of crossing initiation time within the limits](../figures/pipeline/hist_time_filtered.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/hist_time_filtered.html)
*The same distribution restricted to `min_waiting_time` to `max_waiting_time`, the range used for every average.*

[![Initiation time and its measurement floor](../figures/pipeline/structure_time_floor.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/structure_time_floor.html)
*Initiation times of all 3,895 analysed tracks. The estimator cannot measure a wait shorter than its floor of 1.0 s (three stationary checks of `check_per_sec_time`; 9.2% of tracks sit at it), and values come in steps of one third of a second. Short waits are therefore rounded up, which is why the distribution starts with a peak.*

## Cities and continents

[![Countries covered](../figures/pipeline/world_map.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/world_map.html)
*Countries with at least one analysed city (orange).*

[![Analysed cities](../figures/pipeline/mapbox_map.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/mapbox_map.html)
*The analysed cities, coloured by continent. The companion map `mapbox_map_time` (city footage on a map) needs a map-tile API key to render its background, so it is not shown here.*

[![Distributions per continent](../figures/pipeline/structure_continent_distributions.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/structure_continent_distributions.html)
*City averages per continent: crossing speed (left), initiation time (middle) and the share of crossings made where there are no traffic signals (right), each with a Kruskal-Wallis test across continents. Speeds differ between continents (H = 9.7, p = 0.02), initiation times do not (p = 0.21), and the share of crossings without traffic signals differs strongly (p < 0.001), being highest in Asia and Africa. Africa and South America have only a few cities among the top 100, so their boxes are uncertain.*

[![Day against night](../figures/pipeline/structure_day_night.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/structure_day_night.html)
*Day against night in the same cities: mean crossing speed (left, for cities with at least 1 and at least 10 tracks in both conditions) and mean initiation time (right). None of the differences is significant (paired tests, p = 0.71 to 0.90); most footage is from daytime, so night-time averages rest on fewer crossings.*

[![Crossings with traffic equipment](../figures/pipeline/crossings_with_traffic_equipment_avg.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/crossings_with_traffic_equipment_avg.html)
*Crossings per city made at traffic signals, normalised by footage, sorted from most to fewest (Hong Kong and London highest), with daytime (red) and night-time (blue) stacked.*

[![Crossings without traffic equipment](../figures/pipeline/crossings_without_traffic_equipment_avg.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/crossings_without_traffic_equipment_avg.html)
*The same for crossings made away from traffic signals.*

[![Crossings with against without traffic lights](../figures/pipeline/scatter_with_trf_light_norm-without_trf_light_norm.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/scatter_with_trf_light_norm-without_trf_light_norm.html)
*Per city, crossings with traffic lights against crossings without them, both normalised by footage, coloured by continent. Cities far up the vertical axis, such as Sylhet and Samarkand, cross mostly away from signals.*

[![Footage against pedestrians detected](../figures/pipeline/scatter_total_time-person.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/scatter_total_time-person.html)
*Per city, the footage analysed (seconds) against the number of pedestrians detected in it. Cities on the far right needed long stretches of footage to reach 100 crossings (Sacramento, Anchorage).*

<details>
<summary><b>Crossing speed per city (bar charts)</b></summary>

[![speed crossing avg](../figures/pipeline/speed_crossing_avg.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/speed_crossing_avg.html)
*Mean crossing speed per city, day and night combined, sorted from fastest to slowest and coloured by continent.*

[![speed crossing avg day](../figures/pipeline/speed_crossing_avg_day.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/speed_crossing_avg_day.html)
*The same for daytime crossings.*

[![speed crossing avg night](../figures/pipeline/speed_crossing_avg_night.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/speed_crossing_avg_night.html)
*The same for night-time crossings; fewer cities have enough night footage.*

[![speed crossing alphabetical](../figures/pipeline/speed_crossing_alphabetical.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/speed_crossing_alphabetical.html)
*Mean crossing speed per city, day and night combined, in alphabetical order, to look up a city.*

[![speed crossing alphabetical day](../figures/pipeline/speed_crossing_alphabetical_day.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/speed_crossing_alphabetical_day.html)
*The same for daytime crossings.*

[![speed crossing alphabetical night](../figures/pipeline/speed_crossing_alphabetical_night.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/speed_crossing_alphabetical_night.html)
*The same for night-time crossings.*

</details>

<details>
<summary><b>Crossing initiation time per city (bar charts)</b></summary>

[![time crossing avg](../figures/pipeline/time_crossing_avg.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/time_crossing_avg.html)
*Mean crossing initiation time per city, day and night combined, sorted from longest to shortest wait.*

[![time crossing avg day](../figures/pipeline/time_crossing_avg_day.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/time_crossing_avg_day.html)
*The same for daytime crossings.*

[![time crossing avg night](../figures/pipeline/time_crossing_avg_night.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/time_crossing_avg_night.html)
*The same for night-time crossings.*

[![time crossing alphabetical](../figures/pipeline/time_crossing_alphabetical.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/time_crossing_alphabetical.html)
*Mean crossing initiation time per city in alphabetical order.*

[![time crossing alphabetical day](../figures/pipeline/time_crossing_alphabetical_day.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/time_crossing_alphabetical_day.html)
*The same for daytime crossings.*

[![time crossing alphabetical night](../figures/pipeline/time_crossing_alphabetical_night.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/time_crossing_alphabetical_night.html)
*The same for night-time crossings.*

</details>

## What explains the differences between cities

[![Correlations with city indicators](../figures/pipeline/structure_gradient_correlations.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/structure_gradient_correlations.html)
*Spearman correlation of each city's mean crossing speed (left) and initiation time (right) with city indicators. Only average height (rho = 0.29, p < 0.01) and median age (p < 0.05) relate to speed; nothing relates significantly to initiation time. The indicators are correlated with each other, so these are pointers rather than separate effects.*

[![Principal components of the city averages](../figures/pipeline/structure_pca_cloud.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/structure_pca_cloud.html)
*Cities on the first two principal components of speed, initiation time, crossings per hour and share of unsignalised crossings, coloured by continent, with each variable's direction as an arrow. The cities form one continuum rather than distinct groups (Hopkins statistic 0.47, close to random; best silhouette 0.27).*

[![Cluster diagnostics](../figures/pipeline/structure_cluster_diagnostics.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/structure_cluster_diagnostics.html)
*Silhouette score and gap statistic for 2 to 6 clusters. Both stay low, confirming that the cities do not split into distinct types.*

[![Reliability of city averages](../figures/pipeline/structure_reliability.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/structure_reliability.html)
*Split-half reliability of the city averages against the minimum number of analysed tracks per city. City mean speeds are fairly reliable (about 0.63, rising to 0.76 with 50 tracks per city), city mean initiation times much less so (0.23 to 0.52): with 100 crossings per city, of which only some have a measurable wait, waiting times are noisy per city.*

<details>
<summary><b>Speed and initiation time against city indicators (scatter plots)</b></summary>

[![Speed against mobile phone use](../figures/pipeline/scatter_speed_crossing_day_night_locality_avg-cellphone_normalised.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/scatter_speed_crossing_day_night_locality_avg-cellphone_normalised.html)
*City mean crossing speed against mobile phone use, coloured by continent; outlying cities are labelled.*

[![Initiation time against mobile phone use](../figures/pipeline/scatter_time_crossing_day_night_locality_avg-cellphone_normalised.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/scatter_time_crossing_day_night_locality_avg-cellphone_normalised.html)
*City mean initiation time against mobile phone use.*

[![Speed against the Gini coefficient of income inequality](../figures/pipeline/scatter_speed_crossing_day_night_locality_avg-gini.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/scatter_speed_crossing_day_night_locality_avg-gini.html)
*City mean crossing speed against the Gini coefficient of income inequality, coloured by continent; outlying cities are labelled.*

[![Initiation time against the Gini coefficient of income inequality](../figures/pipeline/scatter_time_crossing_day_night_locality_avg-gini.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/scatter_time_crossing_day_night_locality_avg-gini.html)
*City mean initiation time against the Gini coefficient of income inequality.*

[![Speed against the literacy rate](../figures/pipeline/scatter_speed_crossing_day_night_locality_avg-literacy_rate.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/scatter_speed_crossing_day_night_locality_avg-literacy_rate.html)
*City mean crossing speed against the literacy rate, coloured by continent; outlying cities are labelled.*

[![Initiation time against the literacy rate](../figures/pipeline/scatter_time_crossing_day_night_locality_avg-literacy_rate.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/scatter_time_crossing_day_night_locality_avg-literacy_rate.html)
*City mean initiation time against the literacy rate.*

[![Speed against the city's population](../figures/pipeline/scatter_speed_crossing_day_night_locality_avg-population_locality.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/scatter_speed_crossing_day_night_locality_avg-population_locality.html)
*City mean crossing speed against the city's population, coloured by continent; outlying cities are labelled.*

[![Initiation time against the city's population](../figures/pipeline/scatter_time_crossing_day_night_locality_avg-population_locality.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/scatter_time_crossing_day_night_locality_avg-population_locality.html)
*City mean initiation time against the city's population.*

[![Speed against the traffic index](../figures/pipeline/scatter_speed_crossing_day_night_locality_avg-traffic_index.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/scatter_speed_crossing_day_night_locality_avg-traffic_index.html)
*City mean crossing speed against the traffic index, coloured by continent; outlying cities are labelled.*

[![Initiation time against the traffic index](../figures/pipeline/scatter_time_crossing_day_night_locality_avg-traffic_index.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/scatter_time_crossing_day_night_locality_avg-traffic_index.html)
*City mean initiation time against the traffic index.*

[![Speed against traffic mortality per 100,000 people](../figures/pipeline/scatter_speed_crossing_day_night_locality_avg-traffic_mortality.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/scatter_speed_crossing_day_night_locality_avg-traffic_mortality.html)
*City mean crossing speed against traffic mortality per 100,000 people, coloured by continent; outlying cities are labelled.*

[![Initiation time against traffic mortality per 100,000 people](../figures/pipeline/scatter_time_crossing_day_night_locality_avg-traffic_mortality.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/scatter_time_crossing_day_night_locality_avg-traffic_mortality.html)
*City mean initiation time against traffic mortality per 100,000 people.*

[![Speed against initiation time](../figures/pipeline/scatter_speed_crossing_day_night_locality_avg-time_crossing_day_night_locality_avg.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/scatter_speed_crossing_day_night_locality_avg-time_crossing_day_night_locality_avg.html)
*City mean crossing speed against mean initiation time, day and night combined. The two are unrelated: cities that wait longer do not cross faster or slower.*

[![Speed against initiation time by day](../figures/pipeline/scatter_speed_crossing_day_locality-time_crossing_day_locality.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/scatter_speed_crossing_day_locality-time_crossing_day_locality.html)
*The same for daytime crossings.*

[![Speed against initiation time by night](../figures/pipeline/scatter_speed_crossing_night_locality-time_crossing_night_locality.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/scatter_speed_crossing_night_locality-time_crossing_night_locality.html)
*The same for night-time crossings.*

</details>

<details>
<summary><b>Correlation matrices</b></summary>

[![Correlation matrix, all cities](../figures/pipeline/correlation_matrix_heatmap_averaged.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/correlation_matrix_heatmap_averaged.html)
*Spearman correlations between every city variable (crossing counts, detected objects, speed, initiation time and city indicators) over all cities, day and night combined.*

[![Correlation matrix, day](../figures/pipeline/correlation_matrix_heatmap_day.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/correlation_matrix_heatmap_day.html)
*The same for daytime values.*

[![Correlation matrix, night](../figures/pipeline/correlation_matrix_heatmap_night.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/correlation_matrix_heatmap_night.html)
*The same for night-time values.*

[![Correlation matrix, Asia](../figures/pipeline/correlation_matrix_heatmap_Asia.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/correlation_matrix_heatmap_Asia.html)
*The same over the cities in Asia.*

[![Correlation matrix, Europe](../figures/pipeline/correlation_matrix_heatmap_Europe.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/correlation_matrix_heatmap_Europe.html)
*The same over the cities in Europe.*

[![Correlation matrix, North America](../figures/pipeline/correlation_matrix_heatmap_North%20America.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/correlation_matrix_heatmap_North%20America.html)
*The same over the cities in North America.*

[![Correlation matrix, South America](../figures/pipeline/correlation_matrix_heatmap_South%20America.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/correlation_matrix_heatmap_South%20America.html)
*The same over the cities in South America. Few cities, so read with care.*

[![Correlation matrix, Oceania](../figures/pipeline/correlation_matrix_heatmap_Oceania.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/correlation_matrix_heatmap_Oceania.html)
*The same over the cities in Oceania. Few cities, so read with care.*

[![Correlation matrix, Africa](../figures/pipeline/correlation_matrix_heatmap_Africa.png)](https://htmlpreview.github.io/?https://github.com/crowd-dataset/crowd-city/blob/main/figures/pipeline/correlation_matrix_heatmap_Africa.html)
*The same over the cities in Africa. With only a few cities in Africa, nearly every correlation is ±1 and carries no information.*

</details>
