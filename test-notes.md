3.a
```python 
#Create a query that returns the name of the most popular item in every state and the state.*
WITH 
	m
AS (
	SELECT
		c.state,
		t.product_id,
		t.customer_id,
		c.customer_id,
		count(*) ct
	FROM
		customers c
	JOIN 
		transactions t
	ON 
		t.customer_id = c.customer_id
	GROUP BY
		c.state, t.product_id
	ORDER BY ct DESC, c.state, t.product_id
)

SELECT one.product_id, p.product_id, p.product_name, one.state
FROM products p
INNER JOIN
(SELECT m.product_id, MAX(m.ct) as mx, m.state
	FROM m
	GROUP BY m.state) one
ON 
	one.product_id = p.product_id
ORDER BY one.state

/*
"8"	"8"	" E. Vixen"	"AK"
"19"	"19"	" Earbang"	"AL"
"11"	"11"	" Captain Bamboo"	"AR"
"5"	"5"	" Airplex"	"DC"
"4"	"4"	" DyeNamo"	"IA"
"9"	"9"	" Affluex"	"ID"
"1"	"1"	" Ear Blind"	"IN"
"21"	"21"	" Earthmark"	"LA"
"39"	"39"	" Dyenamic"	"MD"
"9"	"9"	" Affluex"	"MN"
"49"	"49"	" DyoRama"	"MO"
"27"	"27"	" Eargo"	"NC"
"45"	"45"	" Capri-corndog"	"OR"
"14"	"14"	"Aesthetic Bug Gloss"	"SC"
"8"	"8"	" E. Vixen"	"SD"
"40"	"40"	" Captain Fennel"	"TN"
"15"	"15"	" Air Bingo"	"TX"
"46"	"46"	" Candy Palanquin"	"VT"
"6"	"6"	" Captain Fennel"	"WA"
"5"	"5"	" Airplex"	"WV"
*/
```

3.b
```python

SELECT
	c.state,
	c.name,
	t.customer_id,
	c.customer_id,
	sum(t.transact_amt) s
FROM
	customers c
JOIN 
	transactions t
ON 
	t.customer_id = c.customer_id
GROUP BY c.name
ORDER BY s DESC 
LIMIT 5

/*
"SD"	"Oran Sawayn"	"5"	"5"	"33773.66"
"MD"	"Nayeli Johnston"	"20"	"20"	"33130.55"
"IN"	"Prof. Carmelo Hodkiewicz"	"22"	"22"	"30644.56"
"WA"	"Ransom Greenholt"	"17"	"17"	"29936.68"
"AK"	"Julian Jacobi"	"26"	"26"	"29211.52"
*/
```
3.c
```python
SELECT
		c.email,
		count(t.product_id) c,
		t.product_id,
		t.customer_id,
		c.customer_id,
		t.transact_at
FROM
	customers c
JOIN 
	transactions t
ON 
	t.customer_id = c.customer_id
WHERE 
	(c.email LIKE '%@gmail.com%' ) AND (t.transact_at >= date('now','-30 day'))
GROUP BY
	t.product_id
ORDER BY c DESC
LIMIT 5

/*the most recent transaction in the SQL DB is on 2018-03-18, so I could replace 'now' with '2018-03-18'.  However, that also yields zero results as no @gmail users made transactions within the prior 30 days of 2018-03-18.*/

/*
0 rows
*/
```

4.a
1. Duration of stay: Too many short stays ("bounces") means either the social/ad campaign attracts the wrong visitors or the new page doesn't appeal to the desired visitors (if the ad campaign is unchanged, we can use the past page durations as a baseline for comparison).
2. Links clicked: Links that are highly clicked help establish visitor profiles/interests (past link clicks can give us a baseline to see if the new design is directing visitors appropriately). 
3. Device/Browser: Knowing how visitors visit tells us something about the demographic and how to be better interact with the users, or where ads could be improved
4. Location: Knowing visitor locations could tell us how successful the ads were or if we are hitting the right people (assuming it is a geographically constrained service)
5. Funnel/opt-in Status:  Knowing how deep users went into the funnel before they left, or if they paid/opt-in explains how successful the page is at conversion
6. Chat bot interaction: This will give us better ideas of visitor interest and profile
7. Video plays/lengths: same as 1 and 2 but for media 

4.b
I assume that the past site's data is available.  If so a comparison between new and old sites would help determine success.

For example, if the site is an opt-in for a lead magnet or if the site is meant to convert, showing a higher rate of opt-ins or conversions would be the best way.  Depending on what the goal of the site is (for instance, affiliate marketing or click-bait to get impressions), we should use that metric to determine success.

Once we have the metric, we perform an A/B test followed by a t-test.  For an A/B test to work we would have to make sure that the only variance between the two instances (old site and new) were the site design.  The site offer (products, pricing), time period (if site activity is not seasonally dependent), the campaign, competitor’s marketing and business are among factors that ideally should be kept the same for both A and B periods. 

First, we determine if the A/B data is normal (with a QQ plot or a histogram).  If it is, we can run a t-test since we have two independent samples.   If the data is not normal, then we can run Moon Median test or Kruskal-Wallis Test (if the visitors are very similar).  Following industry standard (unless some other standard is desired), we calculate the p-value.  A p-value of less than 0.05 is considered significant, meaning that the resulting difference between the new and old site is not random.

4.c
The analysis would then center on trying to find a large cluster of users who convert highly in one version of the website but not in the other and then either offering that other set of users a website that does convert them as well, or allowing them to use the other version which does convert.

Between the two sets A and B, I would seek to create a detailed profile that captures the maximal difference between their converted users.  We would have to find highly correlated features that predict conversion in A but not B and highly correlated features that predict conversion in B but not A.

If there is no found clusters between A and B which offer prediction in this manner, we look at the metrics of both versions of the website and then decide if we can optimize the website for one population or another.  One way is understand how the original website converts a population and then create a new site that addresses the majority of the users not converted by the original site.  The new site’s metrics would then be used to alter the site until it starts to convert the population not converted by the original site. 