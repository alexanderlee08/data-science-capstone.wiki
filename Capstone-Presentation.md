This capstone is centered around discovering and predicting trends of San Francisco city building permit issuance. 
 The data for this comes from https://www.kaggle.com/aparnashastry/building-permit-applications-data.

The issuance and completion of building permits allows cities, developers, realtors and residents to understand how a city is changing.  Real estate and real estate development remains one of, if not the most asset intensive industry humans engage in, at least terms of GDP.  The top wealthiest individuals do so because real property is a limited commodity that will often increase with time.  Maximizing returns means buying and selling property in anticipation of above average increases in value.  Property changes in value due to the neighborhood, the residents and changes in business.

There are plenty of direct metrics for determining property value.  Among them are demographics of the residents (including traffic flow, age and income level, density) as well as numbers associated with the property itself, such as the price of transactions and the amount of rent.  An under-explored indirect metric would be the issuance of building permits. 

Building permits can be used to predict future trends for changes in value and use.  Building permits can show which areas are being heavily improved, which can predict increases (or decreases) in rent, transaction and shifts in population and use.  From the municipal level, building permits can tell us how residents respond to changes in the economy, city policy and desired lifestyles.

It is beyond the scope of this capstone to examine too deeply into building permits due to the amount of incomplete information in this dataset.  As a result, we will be looking primarily into the number of permits issued and the number of permits completed.

Due to the type of data involved, we will use some minimal geographical data to help segregate the permits.  For the rest of the analysis we will do a time series analysis and see if there are any trends that can tell us what is happening the city of San Francisco.

# Dataset Exploration and Preprocessing

Before we dive into creating time series for permit creation with ARIMA, there are a variety of directions we can go.

## Considerations of Method
Here is a list of considerations for finding better results.  We will not be pursuing these as each of these will take more time than is necessary for this project.

1. We could use SARIMAX, the seasonal version of ARIMA.  The seasonal value in none of the Areas was very high, so I did not consider it.

2. We could use pyramind's algorithm auto_arima with a wide variety of variables.  I chose not to do this because I wanted to demonstrate my understanding of the basic time series analysis.  I also wanted to show off how I could learn a complex topic fairly quickly.

2.1 We could also use MSE instead of AIC in order to see if minimizing MSE could give us better predictions.

3. We could split the area into any number of ways, including:

3.1 ...using forms of clustering in order to attempt to understand relationships for each permit.  

3.2 ...charting the times in which permits were opened, and group areas that generally open permits together.

3.3 ...getting a baseline for permits open for all areas at all times and then -- subtract that baseline from the entire dataset and see if there are any patterns -- see if per area there was some relationship

3.4 ...running ARIMA or SARIMAX on each neighborhood as named by the dataset and then create a heat map for which areas tend to open faster.  This would allow for a graphical representation of clustering.

4. Since time series is dependent on the period with autocorrelation, we could use a Fourier transform in order to align the periods.  When we do that, we could describe the time series as a compression of many Fourier transformations.  We could then use those Fourier transformations to make predictions (per area).

4.1. We could combine Fourier transform for neighborhoods with similar patterns in order to group the areas.

5. We could also use XGBoost to predict results for a timeseries.

Grouping the areas by their trends, could give us a better idea of where to invest our dollars, if we were an investor or a city official trying to staff the city.

These are just a few other considerations for how to add to this study.

## Considerations for features

Beyond looking at the 5 areas, two other dimensions for permits might be to examine either the type of permit or the relationship of date completed to date started.

As it turns out, the type of permit is mostly irrelevant since the vast majority (about 90%) of the permits are type 8, "Over the counter alterations" so these are nothing major.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/download-2.png)

So this doesn't help.

When adding the date of completion, we get a bunch more balanced distribution with slightly more than half the permits not being completed.

incomplete: 101709
complete: 97191

So this is pretty promising.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/download-8.png)

When we look at (in)completion in terms of a time series, however, the results are less than stellar.  Essentially for each area, we see a tradeoff between completed and incompleted permits.  As we approach the present, there is a definite tradeoff between the number completed and the number incompleted.  Intuitively this makes sense.  As we approach the present, it becomes more obvious that there is less time for a permit to be completed.

The tradeoff happens around mid-2015.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/area.png)

When we look at this chart, from the first year 2013, there is an increase in the number of incomplete permits. 
 Is this a trend or is this due to how shallow the dataset is (we approach the present moment fairly quickly)?  One year isn't enough to establish a baseline.  So trying to train and predict whether or not a permit will be completed will not give confident results.

What we have left as far as problems to examine, are to find trends in permit creation for each area, since that will tell us where an anticipated change in investment is happening, if there is any.

So let's stick with the basic permit info.

## Data Engineering

The first thing to do is to import the data.  We will also drop some of the largely incomplete columns and then extract the year and month data since that will help us prepare a time series.

```python
df = pd.read_csv('Google Drive/Python/capstone/Building_Permits.csv')
df2 = df.drop(['Street Number Suffix', 'Fire Only Permit', 'Unit', 'Unit Suffix', 'Structural Notification', 'Voluntary Soft-Story Retrofit', 'TIDF Compliance', 'Site Permit'], axis=1)
```

A quick examination of this data reveals how much of the information is missing.

```python
<class 'pandas.core.frame.DataFrame'>
RangeIndex: 198900 entries, 0 to 198899
Data columns (total 36 columns):
Permit Number                             198900 non-null object
Permit Type                               198900 non-null int64
Permit Type Definition                    198900 non-null object
Permit Creation Date                      198900 non-null object
Block                                     198900 non-null object
Lot                                       198900 non-null object
Street Number                             198900 non-null int64
Street Name                               198900 non-null object
Street Suffix                             196132 non-null object
Description                               198610 non-null object
Current Status                            198900 non-null object
Current Status Date                       198900 non-null object
Filed Date                                198900 non-null object
Issued Date                               183960 non-null object
Completed Date                            97191 non-null object
First Construction Document Date          183954 non-null object
Number of Existing Stories                156116 non-null float64
Number of Proposed Stories                156032 non-null float64
Permit Expiration Date                    147020 non-null object
Estimated Cost                            160834 non-null float64
Revised Cost                              192834 non-null float64
Existing Use                              157786 non-null object
Existing Units                            147362 non-null float64
Proposed Use                              156461 non-null object
Proposed Units                            147989 non-null float64
Plansets                                  161591 non-null float64
Existing Construction Type                155534 non-null float64
Existing Construction Type Description    155534 non-null object
Proposed Construction Type                155738 non-null float64
Proposed Construction Type Description    155738 non-null object
Supervisor District                       197183 non-null float64
Neighborhoods - Analysis Boundaries       197175 non-null object
Zipcode                                   197184 non-null float64
Location                                  197200 non-null object
Record ID                                 198900 non-null int64
Year                                      198900 non-null object
dtypes: float64(11), int64(3), object(22)
memory usage: 54.6+ MB
```

Although the numbers look fairly complete for each column, overall the distribution leads to most rows having at least one NaN.  This may be because the types of permit work may not require filling out each column.  The basic permit information, however, is complete, so we can go off that.

Let's prepare the initial look at the time series.

## Creating the time series

```python
#extracting time info
df2['Year'] = df2['Permit Creation Date'].apply(lambda x: x.split('/')[2])
df2['Month'] = df2['Permit Creation Date'].apply(lambda x: x.split('/')[0])
```

For a time series, we also want complete years.  Looking at just a few locations, the distribution of the dates gives complete years for 2013-2017 with 2018 only having the first two months of data.

Since permits are probably seasonal (following the business and budgeting cycle), having only two months of 2018 doesn't let us have a full year.  So most likely we will ignore 2018.  If we do predictions for validation, we would do them only on 2017, which will be 1/4 of the remaining dataset (minus 2018).

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/download-1.png)

There is a good size amount of data but it is manageable.  Notice that there is a slight trend upwards as we approach the present.  Let's see how we can decide geographically how to understand this permit information.

## Creating the geographical categories

Given the number of permits, we can try to use the given 'Location' column, however that also proves problematic as there are 42 different locations.

Here is a map of the permit locations via the GPS coordinates for 2018.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/newplot%20(1).png)

Since 42 locations are too many for us to handle, and we are after general trends, it may make sense to aggregate the neighborhood locations into fewer areas.  I have some cursory knowledge of San Francisco.  I created the areas I split them according to geographic aggregates of the 42 locations.  I ended with 5 areas like so.

```python
locations = df['Neighborhoods - Analysis Boundaries'].unique()

areas = list()
areas.append(['North Beach', 'Japantown', 'Treasure Island', 'Western Addition', 'Marina', 'Financial District/South Beach', 'Chinatown', 'Pacific Heights', 'Hayes Valley', 'Nob Hill', 'Russian Hill', 'Tenderloin'])
areas.append(['Presidio Heights', 'Presidio', 'Outer Richmond', 'Inner Richmond', 'Golden Gate Park', 'Seacliff', 'Lone Mountain/USF'])
areas.append(['Sunset/Parkside', 'Inner Sunset', 'West of Twin Peaks', 'Lakeshore', 'Oceanview/Merced/Ingleside'])
areas.append(['Twin Peaks', 'Glen Park', 'South of Market', 'Mission Bay', 'Bernal Heights', 'Mission', 'Noe Valley', 'Castro/Upper Market', 'Haight Ashbury', 'Potrero Hill'])
areas.append(['McLaren Park', 'Outer Mission', 'Excelsior', 'Portola', 'Bayview Hunters Point', 'Visitacion Valley'])

def area_group(x):
    for i, area in enumerate(areas):
        if (x in area):
            return i

df2['Area'] = df2['Neighborhoods - Analysis Boundaries'].apply(lambda x: area_group(x))

import math
import plotly.graph_objs as go

def split_lat(x):
    x = str(x)
    x = x[1:]
    x = x[:-1]
    return x.split(',')[0]

def split_long(x):
    x = str(x)
    x = x[1:]
    x = x[:-1]
    return x.split(',')[1]

colors = ["#FF0000", "#00FF00", "#0000FF", "#444444", "#CCCC00"]

data = list()
i = 0
for i in range(5):
    df3 = df2[(df2['Year'] == '2018') & (df2['Area'] == i)]
    loc = df3['Location']
    neigh = 'area ' + str(i)
    
    lat = loc.apply(lambda x: split_lat(x))
    long = loc.apply(lambda x: split_long(x))

    data.append(go.Scattermapbox(
                name = neigh,
                lat= lat,
                lon= long,
                mode='markers',
                marker=dict(
                    size= 5,
                    color = colors[i],
                    opacity = .8,
                ),
              ))
    i += 1

layout = go.Layout(autosize=False,
                   mapbox= dict(
                                bearing=0,
                                pitch=0,
                                zoom=11,
                                center= dict(
                                         lat=37.7648,
                                         lon=-122.463),
                               ),
                    width=1024,
                    height=640, title = "Permit Layout via group")

fig = dict( data=data, layout=layout )
py.iplot( fig, filename='sf-permits-coloration-groups' )
```

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/newplot.png)

# Model Construction

For a time series analysis we will stick with either ARIMA or Seasonal Arima (SARIMAX).  Although the pyramid library has an auto-arima function, which I have used, I will attempt to find the values manually, simply to demonstrate my understanding of these relationships.

Although intuitively all areas should show a seasonal (yearly) trend, some areas may be more or less prone to these changes.  

ARIMA or SARIMAX may or may not be appropriate for the data.  This step however, should be to get a baseline.  So the first dataset that we will examine will be the entire set.  Since we want to find areas of development for the purposes of allocating resources (as a city or as a developer/investor) we want to find areas of growth that are higher than other areas.  Examining the entire city will give us a better feel for comparing what is a higher rate of growth.

## The entire city

The first step when examining a time series, beyond looking at the data, is to determine if the series is stationary.  Since ARIMA and SARIMAX only work on series that have a relatively consistent mean and deviation as the models work off integrating autocorrelation/differences of the same instance per period with a rolling average.  As is standard practice, there are two methods for determining stationarity.  The first is to do a rolling mean and standard deviation and to chart the difference.  The second is to run an Augmented Dickey-Fuller test.  An Augmented Dickey-Fuller test is a way of seeing whether or not a trend will be explosive or not; essentially the Augmented Dickey-Fuller test attempts to calculate whether or not there is a unit root to the time series.  If there is, then the time series does not have a trend over time -- meaning that the value of the series is not a function of time.

To run both tests, I have this function.  It is best to put both these tests in a function since I will be running this test often.

```python
def check_stationarity(timeseries):
    
    #Determing rolling statistics
    rolling_mean = pd.DataFrame(timeseries).rolling(window=2,center=False).mean() 
    rolling_std = pd.DataFrame(timeseries).rolling(window=2,center=False).std()

    #Plot rolling statistics:
    original = plt.plot(range(len(timeseries)), timeseries, color='blue',label='Original')
    mean = plt.plot(rolling_mean.index, rolling_mean.values, color='red', label='Rolling Mean')
    std = plt.plot(rolling_std.index, rolling_std.values, color='black', label = 'Rolling Std')
    plt.legend(loc='best')
    plt.title('Rolling Mean & Standard Deviation')
    plt.show(block=False)
    
    #Perform Dickey-Fuller test:
    print ('Results of Dickey-Fuller Test:')
    dickey_fuller_test = adfuller(timeseries, autolag='AIC')
    dfresults = pd.Series(dickey_fuller_test[0:4], index=['Test Statistic','p-value','#Lags Used','Number of Observations Used'])
    for key,value in dickey_fuller_test[4].items():
        dfresults['Critical Value (%s)'%key] = value
    print (dfresults)
```

Since I may be checking for seasonality, I have decided only to model the complete years.

```python
years = [2013, 2014, 2015, 2016, 2017]
months = ['01', '02', '03', '04', '05', '06', '07', '08', '09', '10', '11', '12']
all = list()
for year in years:
    for month in months:
        temp1 = len(df2[(df2['Year'] ==  str(year)) & (df2['Month'] == str(month))])
        all.append(temp1)
```

Checking the stationarity yields the unsurprising result that there is infact a trend, although very slight as we saw from the chart in "creating the time series" where I show the total number of permits per year.  It is reproduced here:

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/download-1.png)

```python
check_stationarity(all)
```

Here we see that regardless of the different lags used for autoregression, with a p-value greater than .05 the series is not stationary.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/downl1oad-9.png)

There are various methods for attempting to deal with stationarity, such as taking the square root or the log.  These methods lower the variance or attempt to remove it in a standardized manner so that the stationarity of a series can be modeled.  Afterwards, the scale is replaced by squaring or exponentation.  The favored method appears to be taking the log since growth often follows an accumulative trend, where more of something can begat even more.

So after I take the log I discover that there is still a lack of stationarity.

```python
t1_log = np.log(all)
check_stationarity(t1_log)
```

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/s.png)

In fact, the p-value appears not to have been altered much.  What is going on?  One way to take a look and see if there are seasons or trends is to decompose the series and then to see if there is a pattern in the graphical data.

```python
decomposition = seasonal_decompose(all, freq=12)

trend = decomposition.trend
seasonal = decomposition.seasonal
residual = decomposition.resid

# Select the most recent weeks 

plt.subplot(411)
plt.plot(range(len(all)), all, label='Original')
plt.xticks(ticks, dates)
plt.legend(loc='best')
plt.subplot(412)
plt.plot(range(len(all)), trend, label='Trend')
plt.xticks(ticks, dates)
plt.legend(loc='best')
plt.subplot(413)
plt.plot(range(len(all)), seasonal,label='Seasonality')
plt.xticks(ticks, dates)
plt.legend(loc='best')
plt.subplot(414)
plt.plot(range(len(all)), residual, label='Residuals')
plt.xticks(ticks, dates)
plt.legend(loc='best')
plt.tight_layout()
```

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/tall.png)

From here you can see that there are some patterns, although it is weak.  The economy looks steady, as the trend over these 4 years is that the number of permits pulled seasonally goes up (but not by much, at a difference of .1).  There's also a trend but that is also weak as it varies around 0.1 to 0.2.

To remove the trend and seasonality, I can shift the series by 1.  This is where I subtract the previous value from the current.  This will lead to the first term being NaN (not a number) so I will have to drop this.  This method is one way to see if we can't find a stationarity that we can model.

```python
t1_log_dif = pd.DataFrame(t1_log)- pd.DataFrame(t1_log).shift()
plt.plot(t1_log_dif.index, t1_log_dif.values)
plt.ylabel('variance')
plt.xlabel('time index')
```
![](https://github.com/alexanderlee08/data-science-capstone/blob/master/downl2oad-9.png)

From this, it looks like the series is now pretty even around the mean (of zero).  So I can run a stationarity test on it.

```python
check_stationarity(t1_log_dif.iloc[:,0].values)
```

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/3.png)

Since p-value is less than .05, from here it looks like we've found the stationary core from which to develop our model.

```python
Results of Dickey-Fuller Test:
Test Statistic                -6.328910e+00
p-value                        2.939277e-08
#Lags Used                     1.000000e+01
Number of Observations Used    4.800000e+01
Critical Value (1%)           -3.574589e+00
Critical Value (5%)           -2.923954e+00
Critical Value (10%)          -2.600039e+00
dtype: float64
```

The next step would be to plot the ACF and PACF plots.  Autocorrelation and partial autocorrelation model two separate aspects in the ARIMA model.  Autocorrelation plots the differences between corollary periods, that is the between same time instance but different periods.  Partial autocorrelation plots the moving average.  Both of these can take different lag values.  Since our series doesn't include data that is very deep, as it is only 4 years long, I anticipate that most of the models we will arrive at will have values of either 0, 1 or 2.

I model the shifted log series because that stationarity will allow these plots to show me graphically.  On both graphs, where the value drops to zero, we will have the lag value for each.  Since the drop off will come soon, I only show up to the first 20 values each.

```python
#ACF and PACF plots
t1_log_dif.dropna(inplace=True)

lag_auto_corr = acf(t1_log_dif, nlags=20)
lag_par_auto_corr = pacf(t1_log_dif, method='ols', nlags=20)

#Plot ACF: 
plt.figure(figsize=(20,5))
plt.subplot(121) 
plt.plot(lag_auto_corr)
plt.axhline(y=0,linestyle='--',color='black')
plt.axhline(y=-1.96/np.sqrt(len(t1_log_dif)),linestyle='--',color='black')
plt.axhline(y=1.96/np.sqrt(len(t1_log_dif)),linestyle='--',color='black')
plt.xticks(range(20))
plt.title('Autocorrelation Function')

#Plot PACF:
plt.subplot(122)
plt.plot(lag_par_auto_corr)
plt.axhline(y=0,linestyle='--',color='black')
plt.axhline(y=-1.96/np.sqrt(len(t1_log_dif)),linestyle='--',color='black')
plt.axhline(y=1.96/np.sqrt(len(t1_log_dif)),linestyle='--',color='black')
plt.xticks(range(20))
plt.title('Partial Autocorrelation Function')
plt.tight_layout()
```

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/download-12.png)

Here we see the values are at about 1 for each.  We can check how well the model works by seeing the distribution of the residuals.  To do this, we fit the ARIMA model and then plot the distribution of the residuals.

```python
model = ARIMA(t1_log, order=(1,1,1))  
results_ARIMA = model.fit(disp=-1)  
print(results_ARIMA.summary())
residuals = DataFrame(results_ARIMA.resid)
residuals.plot(kind='kde')
print(residuals.describe())

#results:

                             ARIMA Model Results                              
==============================================================================
Dep. Variable:                    D.y   No. Observations:                   59
Model:                 ARIMA(1, 1, 1)   Log Likelihood                  53.120
Method:                       css-mle   S.D. of innovations              0.096
Date:                Tue, 13 Nov 2018   AIC                            -98.240
Time:                        23:39:25   BIC                            -89.930
Sample:                             1   HQIC                           -94.996
                                                                              
==============================================================================
                 coef    std err          z      P>|z|      [0.025      0.975]
------------------------------------------------------------------------------
const          0.0033      0.001      2.596      0.012       0.001       0.006
ar.L1.D.y      0.4584      0.120      3.807      0.000       0.222       0.694
ma.L1.D.y     -1.0000      0.046    -21.687      0.000      -1.090      -0.910
                                    Roots                                    
=============================================================================
                  Real          Imaginary           Modulus         Frequency
-----------------------------------------------------------------------------
AR.1            2.1814           +0.0000j            2.1814            0.0000
MA.1            1.0000           +0.0000j            1.0000            0.0000
-----------------------------------------------------------------------------
               0
count  59.000000
mean    0.005528
std     0.098523
min    -0.254769
25%    -0.058614
50%     0.016272
75%     0.081088
max     0.230979
```

These results look good, with the mean of the residuals very close to zero.  The distribution of the residuals looks pretty normal as well.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/download-13.png)

Now we can get to forecasting.

Now we can run a rolling forecast on the log values without the shift, since we want to get a prediction of values that can be exponentiated to get us back to the original scale.

A rolling forecast will recreate the ARIMA values based on each new value.

```python
size = int(len(t1_log) - 12)
train, test = t1_log[0:size], t1_log[size:len(t1_log)]
historical = [x for x in train]
predictions = list()

print('Printing Predicted vs Expected Values...')
print('\n')
for t in range(len(test)):
    model = ARIMA(historical, order=(1,1,1))
    model_fit = model.fit(disp=-1)
    output = model_fit.forecast()
    yhat = output[0]
    predictions.append(float(yhat))
    observed = test[t]
    historical.append(observed)
    print('Predicted Rate = %f, Expected Rate = %f' % (yhat, observed))

error = mean_squared_error(test, predictions)

print('\n')
print('Printing Mean Squared Error of Predictions...')
print('Test MSE: %.6f' % error)

predictions_series = pd.Series(predictions, index = range(len(test)))

#results:
Printing Predicted vs Expected Values...

Predicted Rate = 8.122504, Expected Rate = 7.854769
Predicted Rate = 8.004692, Expected Rate = 7.890583
Predicted Rate = 7.995195, Expected Rate = 8.142354
Predicted Rate = 8.130230, Expected Rate = 8.018955
Predicted Rate = 8.073206, Expected Rate = 8.185350
Predicted Rate = 8.150817, Expected Rate = 8.209580
Predicted Rate = 8.168397, Expected Rate = 8.135054
Predicted Rate = 8.137309, Expected Rate = 8.373323
Predicted Rate = 8.252590, Expected Rate = 8.378850
Predicted Rate = 8.278266, Expected Rate = 8.218787
Predicted Rate = 8.202158, Expected Rate = 8.093157
Predicted Rate = 8.141676, Expected Rate = 8.035603


Printing Mean Squared Error of Predictions...
Test MSE: 0.019516
```
This is a pretty low error at 2% but let's see if we can't do better in each of the areas.  From the graph, the area that is in grey is the area with a 95% confidence interval.  Most of the predictions are within the area, but there is a deviation in the summer of 2017 that happened before it was predicted to happen.  Other than that, the graph looks accurate.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/222.png)

Let's see if we can't beat this prediction based on some of the geographical localizations.

## Areas

For all the areas, the data is split differently.  This is how I split the dataset into areas:

```python
timeseries = list()
years = [2013, 2014, 2015, 2016, 2017]
months = ['01', '02', '03', '04', '05', '06', '07', '08', '09', '10', '11', '12']
for i in range(5):
    temp = list()
    for year in years:
        for month in months:
            temp.append(len(df2[(df2['Area'] == i) & (df2['Year'] ==  str(year)) & (df2['Month'] == str(month))]))
    timeseries.append(temp)
```

### Area 0 North East

The north east has many tall buildings.  I do not think I need to restate the process with the same details because it is very much like the process above.  

To take a brief look at the decomposition I notice that there is weak seasonality and there is a steady but weak trend.  I say this trend is weak because the permit numbers in the thousand and the increase a hundred or so.  I assume that this is mainly because the northeast area has established properties, so there isn't that much improvement to be made overall although there must be a change of businesses moving in and out of commercial units (assuming it takes a permit to do tenant improvements for commercial property).

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/t0.png)

Here is the initial rolling mean and std:

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/2231.png)

When checking the stationarity of the unaltered time series, I get a p-value of 0.799229.  When I take the log, the p-value is 0.795064.  When I take the difference, I find stationarity.  This is the Dickey-Fuller test for the logged difference. 

```python
Results of Dickey-Fuller Test:
Test Statistic                -6.219267e+00
p-value                        5.271992e-08
#Lags Used                     1.000000e+01
Number of Observations Used    4.800000e+01
Critical Value (1%)           -3.574589e+00
Critical Value (5%)           -2.923954e+00
Critical Value (10%)          -2.600039e+00
dtype: float64
```

I then run ACF and PACF and get the values of 1 and 1.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/download-14.png)

Now I check the residual distribution, just to see if I should proceed with the results.

```python
                             ARIMA Model Results                              
==============================================================================
Dep. Variable:                    D.y   No. Observations:                   59
Model:                 ARIMA(1, 1, 1)   Log Likelihood                  47.354
Method:                       css-mle   S.D. of innovations              0.105
Date:                Fri, 16 Nov 2018   AIC                            -86.708
Time:                        23:03:14   BIC                            -78.398
Sample:                             1   HQIC                           -83.464
                                                                              
==============================================================================
                 coef    std err          z      P>|z|      [0.025      0.975]
------------------------------------------------------------------------------
const          0.0033      0.001      2.811      0.007       0.001       0.006
ar.L1.D.y      0.3452      0.128      2.696      0.009       0.094       0.596
ma.L1.D.y     -1.0000      0.045    -22.039      0.000      -1.089      -0.911
                                    Roots                                    
=============================================================================
                  Real          Imaginary           Modulus         Frequency
-----------------------------------------------------------------------------
AR.1            2.8972           +0.0000j            2.8972            0.0000
MA.1            1.0000           +0.0000j            1.0000            0.0000
-----------------------------------------------------------------------------
               0
count  59.000000
mean    0.006851
std     0.108876
min    -0.268076
25%    -0.069424
50%     0.014784
75%     0.093702
max     0.241672
```

The curve is nicely distributed around zero so there is very little bias in the model.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/downlo3ad-9.png)

Running these values yields a MSE of 0.016922 which is better than the total city.  This makes sense because the same ACF and PACF values of 1 and 1 will have a greater error for the total city if some other areas are not 1 and 1.

This is the prediction with a rolling forecast.  The rolling forecast and the expected are within the confidence interval, so that's excellent.  There is a shift in the expected rise late 2017 happening sooner, but it is still within the expected range.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/2321.png)

```python
Printing Predicted vs Expected Values...

Predicted Rate = 7.136435, Expected Rate = 6.871091
Predicted Rate = 7.060124, Expected Rate = 6.919684
Predicted Rate = 7.049540, Expected Rate = 7.085064
Predicted Rate = 7.106692, Expected Rate = 7.013016
Predicted Rate = 7.080472, Expected Rate = 7.210080
Predicted Rate = 7.149662, Expected Rate = 7.210818
Predicted Rate = 7.158368, Expected Rate = 7.131699
Predicted Rate = 7.135289, Expected Rate = 7.313887
Predicted Rate = 7.203028, Expected Rate = 7.313220
Predicted Rate = 7.218713, Expected Rate = 7.237778
Predicted Rate = 7.198597, Expected Rate = 7.126891
Predicted Rate = 7.160179, Expected Rate = 6.981006

Printing Mean Squared Error of Predictions...
Test MSE: 0.016922
```

### Area 1 North

This area is mostly residential property between two parks.  The process is essentially the same.  

For the decomposition there appears to be seasonality but there is a steady trend here.  As these neighborhoods are established but with the increase in economic viability, we see this neighborhood changing rapidly, perhaps due to the individuals living there in proximity to downtown.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/t1.png)

Here is the initial rolling mean and std.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/4321.png)

The initial p-value of the stationarity is 0.910256.  After taking the log, the value went to 0.833993.  Taking the difference of the log yielded 0.000008 so we have found stationarity.

```python
Results of Dickey-Fuller Test:
Test Statistic                 -5.219304
p-value                         0.000008
#Lags Used                     10.000000
Number of Observations Used    48.000000
Critical Value (1%)            -3.574589
Critical Value (5%)            -2.923954
Critical Value (10%)           -2.600039
dtype: float64
```

The ACF and PACF charts yielded the same values of 1 and 1.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/download-16.png)

When checking the distribution of the residuals we get this:

The residuals also display a nice normal curve.

```python
                             ARIMA Model Results                              
==============================================================================
Dep. Variable:                    D.y   No. Observations:                   59
Model:                 ARIMA(1, 1, 1)   Log Likelihood                  35.513
Method:                       css-mle   S.D. of innovations              0.129
Date:                Fri, 16 Nov 2018   AIC                            -63.026
Time:                        22:59:15   BIC                            -54.715
Sample:                             1   HQIC                           -59.782
                                                                              
==============================================================================
                 coef    std err          z      P>|z|      [0.025      0.975]
------------------------------------------------------------------------------
const          0.0049      0.002      2.594      0.012       0.001       0.009
ar.L1.D.y      0.5134      0.118      4.345      0.000       0.282       0.745
ma.L1.D.y     -1.0000      0.045    -22.372      0.000      -1.088      -0.912
                                    Roots                                    
=============================================================================
                  Real          Imaginary           Modulus         Frequency
-----------------------------------------------------------------------------
AR.1            1.9478           +0.0000j            1.9478            0.0000
MA.1            1.0000           +0.0000j            1.0000            0.0000
-----------------------------------------------------------------------------
               0
count  59.000000
mean    0.004493
std     0.133439
min    -0.279162
25%    -0.086556
50%     0.022610
75%     0.086715
max     0.313846
```

The mean is very close to zero.  The graph is a little oddly shaped, but still normal.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/3332.png)

```python
Printing Predicted vs Expected Values...

Predicted Rate = 5.879186, Expected Rate = 5.602119
Predicted Rate = 5.746054, Expected Rate = 5.707110
Predicted Rate = 5.786683, Expected Rate = 5.888878
Predicted Rate = 5.877323, Expected Rate = 5.905362
Predicted Rate = 5.890026, Expected Rate = 5.996452
Predicted Rate = 5.939678, Expected Rate = 5.983936
Predicted Rate = 5.941066, Expected Rate = 5.976351
Predicted Rate = 5.942858, Expected Rate = 6.182085
Predicted Rate = 6.058170, Expected Rate = 6.378426
Predicted Rate = 6.212245, Expected Rate = 6.073045
Predicted Rate = 6.035730, Expected Rate = 5.877736
Predicted Rate = 5.930760, Expected Rate = 5.720312

Printing Mean Squared Error of Predictions...
Test MSE: 0.029372
```

Interestingly, the MSE was slightly greater at 0.029372.

The final rolling prediction looks like a better fit, however.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/33.png)

### Area 2

Area 2 is mostly residential.  We follow the same process.  

Again there is not much seasonality, nor is there much of a trend, as it varies around 0.1.  This is in contrast to Area 1, which is also residential.  This may be because the size of this area is much bigger, or it could be because the neighborhoods have working families which are less likely to move due to pressures in changes of price than in Area 1.  Either way, this is speculatory given the scope of this dataset.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/t2.png)

The initial p-value of the stationarity 0.000017 indicating that it is stationary.  Here is the initial rolling mean and std with the initial Dickey-Filler result.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/23412.png)

```python
Results of Dickey-Fuller Test:
Test Statistic                 -5.063911
p-value                         0.000017
#Lags Used                      0.000000
Number of Observations Used    59.000000
Critical Value (1%)            -3.546395
Critical Value (5%)            -2.911939
Critical Value (10%)           -2.593652
dtype: float64
```

Thus we do not need to take the log.  However, since we are calculating the error from data that was logged, we should also take the log of this data in order to be able to compare apples to apples.  The log p-value is 0.000029, which is slightly worse.  Here is the log values of the Dickey-Fuller test.

```python
Results of Dickey-Fuller Test:
Test Statistic                 -4.943742
p-value                         0.000029
#Lags Used                      0.000000
Number of Observations Used    59.000000
Critical Value (1%)            -3.546395
Critical Value (5%)            -2.911939
Critical Value (10%)           -2.593652
dtype: float64
```

Both the log and non-log time series ACF and PACF charts yielded the same values of 2 and 2, which is the maximum values ARIMA can take.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/down2load-9.png)

I get an error when running ARIMA with an order of (2,1,2) however the values of (2,1,1) work.  

A check of the residual yields

```python
                             ARIMA Model Results                              
==============================================================================
Dep. Variable:                    D.y   No. Observations:                   59
Model:                 ARIMA(2, 1, 1)   Log Likelihood                  34.479
Method:                       css-mle   S.D. of innovations              0.135
Date:                Fri, 16 Nov 2018   AIC                            -58.957
Time:                        22:48:03   BIC                            -48.570
Sample:                             1   HQIC                           -54.903
                                                                              
==============================================================================
                 coef    std err          z      P>|z|      [0.025      0.975]
------------------------------------------------------------------------------
const          0.0029      0.012      0.242      0.810      -0.021       0.027
ar.L1.D.y     -1.3806      0.144     -9.576      0.000      -1.663      -1.098
ar.L2.D.y     -0.4369      0.116     -3.783      0.000      -0.663      -0.211
ma.L1.D.y      0.9506      0.106      8.968      0.000       0.743       1.158
                                    Roots                                    
=============================================================================
                  Real          Imaginary           Modulus         Frequency
-----------------------------------------------------------------------------
AR.1           -1.1246           +0.0000j            1.1246            0.5000
AR.2           -2.0352           +0.0000j            2.0352            0.5000
MA.1           -1.0520           +0.0000j            1.0520            0.5000
-----------------------------------------------------------------------------
               0
count  59.000000
mean   -0.000427
std     0.135809
min    -0.275228
25%    -0.098795
50%    -0.003541
75%     0.095249
max     0.419151
```
With a distribution of the residuals being a nice curve.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/downloa2d-9.png)

For (2,1,1) I have a MSE: 0.035429 which is not as good as the baseline.

The prediction is also a little off, as it predicts the peak after the peak happens in 2017.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/downlo4ad-10.png)

```python
Printing Predicted vs Expected Values...

Predicted Rate = 6.067694, Expected Rate = 5.948035
Predicted Rate = 5.963358, Expected Rate = 5.831882
Predicted Rate = 5.853048, Expected Rate = 6.297109
Predicted Rate = 6.218114, Expected Rate = 5.983936
Predicted Rate = 6.126604, Expected Rate = 6.284134
Predicted Rate = 6.117353, Expected Rate = 6.297109
Predicted Rate = 6.334839, Expected Rate = 6.192362
Predicted Rate = 6.215359, Expected Rate = 6.393591
Predicted Rate = 6.271412, Expected Rate = 6.276643
Predicted Rate = 6.277287, Expected Rate = 6.274762
Predicted Rate = 6.256324, Expected Rate = 6.086775
Predicted Rate = 6.190705, Expected Rate = 6.131226

Printing Mean Squared Error of Predictions...
Test MSE: 0.035429
```

### Area 3

Area 3 is a mix of many different areas, including some of the hipster areas which around the time of the 2008 crash were very affordable.

We can also examine the time series by decomposing it.  As all the other seasonality and trends then to be fairly small, so we would expect the same from this time series.  Our expectations are borne out, although we see that this hipster area sees fairly steady rise in development.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/t3.png)

The p-value of the unaltered time series with the Augmented Dickey-Fuller test is 0.285075.  The log p-value is 0.229438.  When taking the difference of the log, the p-value is 0.000280.

Here is the initial rolling mean and std and then the final results of the Dickey-Fuller test.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/6776.png)

```python
Results of Dickey-Fuller Test:
Test Statistic                 -4.414321
p-value                         0.000280
#Lags Used                      0.000000
Number of Observations Used    47.000000
Critical Value (1%)            -3.577848
Critical Value (5%)            -2.925338
Critical Value (10%)           -2.600774
dtype: float64
```

With ACF and PACF we get values of 2 and 2 as the limit but the actual values we can run with are an order of (2,1,1).

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/down4load-9.png)

When we run ARIMA with an order of (2,1,1) we get an MSE of 0.030873.

When we run an analysis on the residuals it turns out that this capture is also fairly accurate.

```python
                             ARIMA Model Results                              
==============================================================================
Dep. Variable:                    D.y   No. Observations:                   58
Model:                 ARIMA(2, 1, 1)   Log Likelihood                  48.745
Method:                       css-mle   S.D. of innovations              0.101
Date:                Sat, 17 Nov 2018   AIC                            -87.489
Time:                        22:46:29   BIC                            -77.187
Sample:                             1   HQIC                           -83.476
                                                                              
==============================================================================
                 coef    std err          z      P>|z|      [0.025      0.975]
------------------------------------------------------------------------------
const          0.0030      0.001      2.651      0.011       0.001       0.005
ar.L1.D.y      0.4579      0.130      3.518      0.001       0.203       0.713
ar.L2.D.y     -0.1323      0.130     -1.020      0.312      -0.386       0.122
ma.L1.D.y     -1.0000      0.050    -20.018      0.000      -1.098      -0.902
                                    Roots                                    
=============================================================================
                  Real          Imaginary           Modulus         Frequency
-----------------------------------------------------------------------------
AR.1            1.7308           -2.1364j            2.7496           -0.1416
AR.2            1.7308           +2.1364j            2.7496            0.1416
MA.1            1.0000           +0.0000j            1.0000            0.0000
-----------------------------------------------------------------------------
               0
count  48.000000
mean   -0.004064
std     0.061816
min    -0.144153
25%    -0.052288
50%     0.006428
75%     0.039156
max     0.105301
```

The mean is close to zero and the distribution of the residuals is fairly normal.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/down444load-9.png)

Forecasting presents us with the overall trend although the peaks are not aligned where they should be.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/tt.png)

```python
Printing Predicted vs Expected Values...

Predicted Rate = 6.948332, Expected Rate = 6.654153
Predicted Rate = 6.808806, Expected Rate = 6.731018
Predicted Rate = 6.849834, Expected Rate = 6.994850
Predicted Rate = 6.999542, Expected Rate = 6.824374
Predicted Rate = 6.875801, Expected Rate = 6.941190
Predicted Rate = 6.941384, Expected Rate = 6.990257
Predicted Rate = 6.958320, Expected Rate = 6.914731
Predicted Rate = 6.922683, Expected Rate = 7.270313
Predicted Rate = 7.184209, Expected Rate = 7.270313
Predicted Rate = 7.166350, Expected Rate = 6.983790
Predicted Rate = 7.121906, Expected Rate = 6.918695
Predicted Rate = 6.955440, Expected Rate = 6.834109

Printing Mean Squared Error of Predictions...
Test MSE: 0.030873
```
Again, a fairly accurate model.

### Area 4 is the outer area of SF, which has many hipster areas that are still in development.

When we look at the decomposition, there seems to be a little stronger seasonality and a stronger trend, which is perhaps expected since this area is less developed than the other, traditionally being a spillover area.  With all the development money and all the ways people want to revolutionize urban living, it makes sense that this underdeveloped area would see more development as we approach the present day, as housing prices rose high enough to make this spillover area worth developing.  Since Area 3 saw development, it makes sense that development would spread further south as the traditionally hip areas get gentrified.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/t4.png)

The p-value of the unaltered time series with the Augmented Dickey-Fuller test is 0.096615.  This is the initial rolling mean and std.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/9981.png)

With the log, the value is 0.096517.  With the difference of the log the value is 4.806022e-21, which is very close to zero.  

```python
Results of Dickey-Fuller Test:
Test Statistic                -1.148826e+01
p-value                        4.806022e-21
#Lags Used                     1.000000e+00
Number of Observations Used    5.700000e+01
Critical Value (1%)           -3.550670e+00
Critical Value (5%)           -2.913766e+00
Critical Value (10%)          -2.594624e+00
dtype: float64
```

When taking the ACF and PACF we return to the baseline values of 1 and 1.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/download1-9.png)

When testing the residuals of ARIMA with an order of (1,1,1) we get

```python
                             ARIMA Model Results                              
==============================================================================
Dep. Variable:                    D.y   No. Observations:                   59
Model:                 ARIMA(1, 1, 1)   Log Likelihood                  10.126
Method:                       css-mle   S.D. of innovations              0.197
Date:                Fri, 16 Nov 2018   AIC                            -12.253
Time:                        23:28:05   BIC                             -3.942
Sample:                             1   HQIC                            -9.009
                                                                              
==============================================================================
                 coef    std err          z      P>|z|      [0.025      0.975]
------------------------------------------------------------------------------
const          0.0047      0.002      2.937      0.005       0.002       0.008
ar.L1.D.y      0.0957      0.131      0.728      0.469      -0.162       0.353
ma.L1.D.y     -1.0000      0.053    -19.018      0.000      -1.103      -0.897
                                    Roots                                    
=============================================================================
                  Real          Imaginary           Modulus         Frequency
-----------------------------------------------------------------------------
AR.1           10.4473           +0.0000j           10.4473            0.0000
MA.1            1.0000           +0.0000j            1.0000            0.0000
-----------------------------------------------------------------------------
               0
count  59.000000
mean   -0.004251
std     0.204980
min    -0.363486
25%    -0.153225
50%     0.006769
75%     0.099890
max     0.661433
```

The distribution looks fairly normal around zero.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/download-59.png)

When running ARIMA with an order of (1,1,1) we get a MSE of 0.031533 which is worse than the baseline.

When running the rolling forecast, we have a difference in when the peak is presented around June of 2017, which is around the time where most of the predictions were also off in other areas.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/55download-10.png)

```python
Printing Predicted vs Expected Values...

Predicted Rate = 5.469841, Expected Rate = 5.129899
Predicted Rate = 5.434817, Expected Rate = 5.075174
Predicted Rate = 5.387262, Expected Rate = 5.402677
Predicted Rate = 5.421213, Expected Rate = 5.420535
Predicted Rate = 5.426836, Expected Rate = 5.455321
Predicted Rate = 5.435504, Expected Rate = 5.537334
Predicted Rate = 5.453787, Expected Rate = 5.493061
Predicted Rate = 5.456771, Expected Rate = 5.634790
Predicted Rate = 5.486359, Expected Rate = 5.556828
Predicted Rate = 5.488959, Expected Rate = 5.472271
Predicted Rate = 5.483731, Expected Rate = 5.298317
Predicted Rate = 5.458323, Expected Rate = 5.680173

Printing Mean Squared Error of Predictions...
Test MSE: 0.031533
```
Our models are all fairly accurate.

# Data Analysis and Conclusion

## Trends

The overall trend is only a slight increase, which isn't too surprising since the overall permit creation number was only trending up slightly.  Area 1 and Area 4 have the greatest upward trend, making up most of the increase.  Area 4 in particular, despite being one of the slimmer areas has one of the larger number of permits as it is an area deep in development.  Area 1 has a smaller number of permits opened, but for the area there was a great increase.

```python
seasonal = list()
trend = list()
for index in range(5):
    temp = list()
    temp1 = list()
    decomposition = seasonal_decompose(timeseries[index], freq=12)

    temp1 = decomposition.trend
    temp = decomposition.seasonal
    seasonal.append(temp)
    trend.append(temp1)

t0 = (np.nanmax(trend[0]) - np.nanmin(trend[0])) / np.nanmean(trend[0])
t1 = (np.nanmax(trend[1]) - np.nanmin(trend[1])) / np.nanmean(trend[1])
t2 = (np.nanmax(trend[2]) - np.nanmin(trend[2])) / np.nanmean(trend[2])
t3 = (np.nanmax(trend[3]) - np.nanmin(trend[3])) / np.nanmean(trend[3])
t4 = (np.nanmax(trend[4]) - np.nanmin(trend[4])) / np.nanmean(trend[4])

plt.scatter([0,1,2,3,4], [t0, t1, t2, t3, t4])
plt.xticks([4, 3, 2, 1, 0])
plt.xlabel('Areas')
plt.ylabel('Absolute Ratio Increase')
plt.title('Comparison of Increase')
```

This chart shows the relative increase for each area over this 4 year period of 2013 to 2017.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/increase2.png)


## Seasonality

When looking at seasonality, Area 4 looks to be the greatest amount of influence as the total city seasonally follows area 4.  The change appears fairly slight overall, so SARIMAX was not examined.

```python
demposition = seasonal_decompose(total, freq=12)

alls = decomposition.seasonal
allt = decomposition.trend

plt.plot(seasonal[0], label='Area 0')
plt.plot(seasonal[1], label='Area 1')
plt.plot(seasonal[2], label='Area 2')
plt.plot(seasonal[3], label='Area 3')
plt.plot(seasonal[4], label='Area 4')
plt.plot(alls, label='All')
plt.legend()
plt.xticks(ticks, dates)
```

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/seasonal.png)

## Model Accuracy
Only Area 0 has a lower MSE than the total SF permit area.  The horizontal line is the mean square error of the entire city.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/1221.png)

Given that the mean of the residuals are all around zero, we can be satisfied that with our limited data (4 years total, with only 3 years to train), our models are actually fairing pretty accurately.  From the MSE and the residual mean, it appears that Area 0 has the both the most accuracy and the greatest bias, but even then the bias is pretty close to zero and the MSE of the other Areas is still under 0.05, meaning the forecasts are fairly accurate.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/dowad-10.png)

## Conclusion

Finally, from this analysis, we can see that Area 4, while the most underdeveloped and southmost area of SF is worth investing and developing in.  Area 1 also has a need for attention.  Since the trends are increasing and the permits are not complete, it's worth speculating that the increase in value for each area is not fully reflected in property values as the most recent permits (which are also a majority of the permits) are not yet complete.

Areas 4 and 1 are also the area that will need the most staffing and attention from the city, assuming that trends continue in the future.

This concludes my presentation.