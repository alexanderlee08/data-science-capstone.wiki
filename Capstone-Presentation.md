This capstone is centered around discovering and predicting trends of San Francisco city building permit issuance. 
 The data for this comes from https://www.kaggle.com/aparnashastry/building-permit-applications-data.

The issuance and completion of building permits allows cities, developers, realtors and residents to understand how a city is changing.  Real estate and real estate development remains one of, if not the most asset intensive industry humans engage in, at least terms of GDP.  The top wealthiest individuals do so because of land and property.  Property increases or decreases in value due to the neighborhood and the residents and users of buildings.

There are plenty of direct metrics for determining property value.  Among them are demographics of the residents (including traffic flow, age and income level, density) as well as numbers associated with the property itself, such as the price of transactions and the amount of rent.  An under explored indirect metric would be the issuance of building permits. 

Building permits can be used to predict future trends for value of property and use.  Building permits can show which areas are being heavily improved, which can predict increases (or decreases) in rent, transaction and shifts in population and use.  From the municipal level, building permits can tell us how residents respond to changes in the economy, city policy and desired lifestyles.

It is beyond the scope of this capstone to examine too deeply into building permits due to the amount of incomplete information in this dataset.  As a result, we will be looking primarily into the number of permits issued and the number of permits completed.

Due to the type of data involved, we will use some minimal geographical data to help segregate the permits.  For the rest of the analysis we will do a time series analysis and see if there isn't any trends that can tell us what is happening the city of San Francisco.

# Data Engineering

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

Since permits are probably seasonal (following the business and budgeting cycle), having only two months of 2018 doesn't let us have a full year.  So most likely we will ignore 2018.  If we do predictions for validation, we would do them only on 2017.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/download-1.png)

There is a good size amount of data but it is manageable.  Let's see how we can decide geographically how to understand this permit information.

## Creating the geographical categories

Given the number of permits, we can try to use the given 'Location' column, however that also proves problematic as there are 42 different locations.

Here is a map of the permit locations via the GPS coordinates for 2018.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/newplot%20(1).png)

Since 42 locations is too many for us to handle, and we are after general trends, it may make sense to aggregate the neighborhood locations into fewer areas.  I have some cursory knowledge of San Francisco.  I created the areas I split them according to geographic aggregates of the 42 locations.  I ended with 5 areas like so.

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

## Other considerations for features

Beyond looking at the 5 areas, two other dimensions for permits might be to examine either the type of permit or the relationship of date completed to date started.

As it turns out, the type of permit is mostly irrelevant since the vast majority (about 90%) of the permits are type 8, "Over the counter alterations" so these are nothing major.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/download-2.png)

So this doesn't help.

When adding the date of completion, we get a bunch more balanced distribution with slightly more than half the permits not being completed.

incomplete: 101709
complete: 97191

So this is pretty promising.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/download-8.png)

When we look at (in)completion in terms of a time series, however, the results are less than stellar.  Essentially for each area, we see a trade off between completed and incompleted permits.  As we approach the present, there is a definite trade off between the number completed and the number incompleted.  Intuitively this makes sense.  As we approach the present, it becomes more obvious that there is less time for a permit to be completed.

For most of these charts, the trade off happens around 2016.

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/download-3.png)
![](https://github.com/alexanderlee08/data-science-capstone/blob/master/download-4.png)
![](https://github.com/alexanderlee08/data-science-capstone/blob/master/download-5.png)
![](https://github.com/alexanderlee08/data-science-capstone/blob/master/download-6.png)
![](https://github.com/alexanderlee08/data-science-capstone/blob/master/download-7.png)

When we look at these charts, from the first year 2013, there is an increase in the number of incompleted permits. 
 Is this a trend or is this due to the closeness of the present?  One year isn't enough to establish a baseline.  So trying to train and predict on whether or not a permit will be completed will not give confident results.

What we have left as far as problems to examine, are to find trends in permit creation for each of the area, since that will tell us where an anticipated change in investment is happening, if there is any.

# Model Construction

For a time series analysis we will stick with either ARIMA or Seasonal Arima (SARIMAX).

Although intuitively all areas should show a seasonal (yearly) trend, some areas may be more or less prone to these changes.  

ARIMA or SARIMAX may or may not be appropriate for the data.  The step however, should be to get a baseline.  So the first dataset that we will examine will be the entire set.  Since we want to find areas of development for the purposes of allocating resources (as a city or as a developer/investor) we want to find areas of growth that are higher than other areas.  Examining the entire city will give us a better feel for comparing what is a higher rate of growth.

The first step when examining a time series, beyond looking at the data is to determine if the series is stationary.  Since ARIMA and SARIMAX only work on series that have a relatively consistent mean and deviation as the models work off integrating autocorrelation/differences of the same instance per period with a rolling average.  As is standard practice, there are two methods for determining stationarity.  The first is to do a rolling mean and average and chart the difference.  The second is to run an Augmented Dickey-Fuller test.  An Augmented Dickey-Fuller test is a way of seeing whether or not a trend will be explosive or not; essentially the Augmented Dickey-Fuller test attempts to calculate whether or not there is a unit root to the time series.  If there is, then the time series does not have a trend over time -- meaning that the value of the series is not a function of time.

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

Checking the stationarity yields the unsurprising result that there is in fact a trend.

```python
check_stationarity(all)
```

Here we see that regardless of the different lags used for autoregression, with a p-value greater than .05 the series is not stationary,

![](https://github.com/alexanderlee08/data-science-capstone/blob/master/Screen%20Shot%202018-11-13%20at%2021.49.58.png)