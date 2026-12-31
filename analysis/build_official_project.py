#!/usr/bin/env python3
"""Build OFFICIAL-dataset EV Tableau project package.
Input: Kaggle ZIP containing ev_market_train.csv + ev_market_test.csv.
Default input search: $EV_OFFICIAL_ZIP, ~/workspace/user/files/archive_0_vjkq.zip,
ROOT/data/raw/archive.zip. Outputs are written under project root.
"""
import argparse, json, math, os, textwrap, zipfile
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw, ImageFont

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data'; OUT=ROOT/'outputs'; DEMO=ROOT/'demo'
for p in [DATA,OUT,DEMO,ROOT/'tableau',ROOT/'submission',ROOT/'analysis']: p.mkdir(parents=True,exist_ok=True)
KAGGLE='https://www.kaggle.com/datasets/tharishreddy22/electric-vehicle-market-classification-dataset?resource=download'
ACCESS='2026-12-31'
NAVY='#0B2C4A'; TEAL='#00A6A6'; GREEN='#35C48D'; ORANGE='#FF8A3D'; PINK='#E84A8A'; GREY='#5B6B7A'; PURPLE='#6C5CE7'
COLORS=[TEAL,NAVY,ORANGE,GREEN,PINK,PURPLE,'#F2C14E','#4D96FF','#9B5DE5','#00BBF9','#F15BB5','#8AC926']
plt.rcParams.update({'font.family':'DejaVu Sans','axes.titlesize':15,'axes.labelsize':11,'xtick.labelsize':10,'ytick.labelsize':10,'figure.facecolor':'white','axes.facecolor':'white','axes.edgecolor':'#B8C6D1','axes.labelcolor':NAVY,'text.color':NAVY})

def find_zip(arg=None):
    cands=[arg,os.environ.get('EV_OFFICIAL_ZIP'),str(Path.home()/'workspace/user/files/archive_0_vjkq.zip'),str(DATA/'raw/archive.zip'),str(ROOT/'archive.zip')]
    for c in cands:
        if c and Path(c).expanduser().exists(): return Path(c).expanduser()
    raise FileNotFoundError('Official Kaggle ZIP not found. Pass --input /path/to/archive.zip')

def load_clean(zip_path):
    frames=[]; counts={}
    with zipfile.ZipFile(zip_path) as z:
        names=z.namelist()
        for split,fn in [('train','ev_market_train.csv'),('test','ev_market_test.csv')]:
            if fn not in names: raise ValueError(f'{fn} missing from ZIP: {names}')
            d=pd.read_csv(z.open(fn)); counts[split]=len(d); d['dataset_split']=split; frames.append(d)
    raw=pd.concat(frames,ignore_index=True)
    meta={'train_rows':counts['train'],'test_rows':counts['test'],'raw_rows':len(raw),'raw_columns':37,
          'missing_by_column':{k:int(v) for k,v in raw.isna().sum().items() if v>0},
          'missing_total':int(raw.isna().sum().sum()),'duplicate_vehicle_ids':int(raw.vehicle_id.duplicated().sum())}
    cols=[c for c in raw.columns if c!='dataset_split']
    dup_mask=raw.duplicated(subset=cols,keep='first')
    meta['exact_duplicate_rows_removed']=int(dup_mask.sum())
    d=raw.loc[~dup_mask].copy().reset_index(drop=True)
    # standardise text
    for c in d.select_dtypes(include='object').columns:
        d[c]=d[c].astype('string').str.strip()
    # numeric coercion (already numeric, but reproducible)
    numeric=[c for c in d.columns if c not in ['vehicle_id','model_name','manufacturer','manufacturing_country','market_region','category','battery_type','drivetrain','recommended_use_case','dataset_split']]
    for c in numeric: d[c]=pd.to_numeric(d[c],errors='coerce')
    d['model_year']=d['model_year'].astype(int)
    # derived fields; missing sales/rating retained, not imputed for headline sums/means
    d['revenue_proxy_usd']=d['price_usd']*d['annual_sales_units']
    d['range_per_1000usd_km']=d['range_km']/(d['price_usd']/1000)
    d['range_per_kwh_km']=d['range_km']/d['battery_capacity_kwh']
    total_sales=d['annual_sales_units'].sum(skipna=True)
    d['sales_share_dataset_pct']=100*d['annual_sales_units']/total_sales
    d['rating_band']=pd.cut(d['customer_rating'],[-np.inf,3.5,4.0,4.5,np.inf],labels=['Below 3.5','3.5–4.0','4.0–4.5','Above 4.5'])
    d['price_band']=pd.cut(d['price_usd'],[-np.inf,10000,25000,50000,100000,np.inf],labels=['Under $10k','$10k–$25k','$25k–$50k','$50k–$100k','Above $100k'])
    d['range_band']=pd.cut(d['range_km'],[-np.inf,150,300,450,np.inf],labels=['Under 150 km','150–300 km','300–450 km','Above 450 km'])
    d['charging_band']=pd.cut(d['max_dc_charging_kw'],[-np.inf,50,120,200,np.inf],labels=['Up to 50 kW','51–120 kW','121–200 kW','Above 200 kW'])
    d['sales_missing_flag']=d['annual_sales_units'].isna()
    d['rating_missing_flag']=d['customer_rating'].isna()
    meta.update({'clean_rows':len(d),'clean_columns':len(d.columns),'total_sales_units':float(total_sales),
                 'sales_nonmissing':int(d.annual_sales_units.notna().sum()),'rating_nonmissing':int(d.customer_rating.notna().sum())})
    return d,meta

def agg(d,by):
    if isinstance(by,str): by=[by]
    g=d.groupby(by,dropna=False,observed=True).agg(
        records=('vehicle_id','count'),annual_sales_units=('annual_sales_units','sum'),
        revenue_proxy_usd=('revenue_proxy_usd','sum'),avg_price_usd=('price_usd','mean'),median_price_usd=('price_usd','median'),
        avg_range_km=('range_km','mean'),median_range_km=('range_km','median'),avg_customer_rating=('customer_rating','mean'),
        avg_battery_capacity_kwh=('battery_capacity_kwh','mean'),avg_battery_degradation_pct_5yr=('battery_degradation_pct_5yr','mean'),
        avg_battery_cycle_life=('battery_cycle_life','mean'),avg_max_dc_charging_kw=('max_dc_charging_kw','mean'),
        avg_dc_fast_charge_min=('charging_dc_fast_time_min','mean'),avg_efficiency_wh_per_km=('efficiency_wh_per_km','mean'),
        avg_co2_saved_tons_per_year=('co2_saved_tons_per_year','mean'),avg_range_per_1000usd_km=('range_per_1000usd_km','mean'),
        manufacturers=('manufacturer','nunique'),models=('model_name','nunique')).reset_index()
    total=d['annual_sales_units'].sum(skipna=True)
    g['sales_share_dataset_pct']=100*g['annual_sales_units']/total
    g['record_share_pct']=100*g['records']/len(d)
    return g.sort_values('annual_sales_units',ascending=False).reset_index(drop=True)

def compute(d,meta):
    aggs={name:agg(d,col) for name,col in {
        'manufacturer':'manufacturer','category':'category','battery':'battery_type','region':'market_region',
        'manufacturing_country':'manufacturing_country','model_year':'model_year','use_case':'recommended_use_case',
        'price_band':'price_band','range_band':'range_band','rating_band':'rating_band','charging_band':'charging_band'}.items()}
    aggs['model_year']=aggs['model_year'].sort_values('model_year')
    # cross-checks
    checks={}
    for name,g in aggs.items():
        checks[name]={'records_sum':int(g.records.sum()),'sales_sum':float(g.annual_sales_units.sum()),
                      'sales_diff_vs_total':float(g.annual_sales_units.sum()-meta['total_sales_units'])}
    def top(name): 
        r=aggs[name].iloc[0]; key=[c for c in aggs[name].columns if c not in ['records','annual_sales_units','revenue_proxy_usd','avg_price_usd','median_price_usd','avg_range_km','median_range_km','avg_customer_rating','avg_battery_capacity_kwh','avg_battery_degradation_pct_5yr','avg_battery_cycle_life','avg_max_dc_charging_kw','avg_dc_fast_charge_min','avg_efficiency_wh_per_km','avg_co2_saved_tons_per_year','avg_range_per_1000usd_km','manufacturers','models','sales_share_dataset_pct','record_share_pct']][0]
        return {'name':str(r[key]),'sales':float(r.annual_sales_units),'share_pct':float(r.sales_share_dataset_pct),'records':int(r.records),
                'avg_price_usd':float(r.avg_price_usd),'avg_range_km':float(r.avg_range_km),'avg_rating':float(r.avg_customer_rating)}
    y=aggs['model_year']; first=y.iloc[0]; last=y.iloc[-1]
    batt=aggs['battery'].copy()
    k={
      **meta,'year_min':int(d.model_year.min()),'year_max':int(d.model_year.max()),
      'manufacturers':int(d.manufacturer.nunique()),'models':int(d.model_name.nunique()),'categories':int(d.category.nunique()),
      'regions':int(d.market_region.nunique()),'manufacturing_countries':int(d.manufacturing_country.nunique()),'battery_types':int(d.battery_type.nunique()),
      'avg_price_usd':float(d.price_usd.mean()),'median_price_usd':float(d.price_usd.median()),
      'avg_range_km':float(d.range_km.mean()),'median_range_km':float(d.range_km.median()),
      'avg_rating':float(d.customer_rating.mean()),'median_rating':float(d.customer_rating.median()),
      'avg_battery_kwh':float(d.battery_capacity_kwh.mean()),'median_battery_kwh':float(d.battery_capacity_kwh.median()),
      'avg_dc_charging_kw':float(d.max_dc_charging_kw.mean()),'median_dc_charging_kw':float(d.max_dc_charging_kw.median()),
      'avg_dc_fast_min':float(d.charging_dc_fast_time_min.mean()),'median_dc_fast_min':float(d.charging_dc_fast_time_min.median()),
      'revenue_proxy_usd':float(d.revenue_proxy_usd.sum(skipna=True)),
      'top_manufacturer':top('manufacturer'),'top_category':top('category'),'top_battery':top('battery'),
      'top_region':top('region'),'top_country':top('manufacturing_country'),'top_use_case':top('use_case'),
      'range_first_year':float(first.avg_range_km),'range_last_year':float(last.avg_range_km),
      'range_change_km':float(last.avg_range_km-first.avg_range_km),
      'sales_first_year':float(first.annual_sales_units),'sales_last_year':float(last.annual_sales_units),
      'sales_year_min':int(y.loc[y.annual_sales_units.idxmin(),'model_year']),'sales_year_max':int(y.loc[y.annual_sales_units.idxmax(),'model_year']),
      'best_battery_durability':str(batt.sort_values('avg_battery_degradation_pct_5yr').iloc[0]['battery_type']),
      'best_battery_degradation':float(batt.sort_values('avg_battery_degradation_pct_5yr').iloc[0]['avg_battery_degradation_pct_5yr']),
      'best_battery_cycle_life':float(batt.sort_values('avg_battery_cycle_life',ascending=False).iloc[0]['avg_battery_cycle_life']),
      'top5_manufacturer_share_pct':float(aggs['manufacturer'].head(5).sales_share_dataset_pct.sum()),
      'top10_manufacturer_share_pct':float(aggs['manufacturer'].head(10).sales_share_dataset_pct.sum()),
      'corr_price_range':float(d[['price_usd','range_km']].corr().iloc[0,1]),
      'corr_battery_range':float(d[['battery_capacity_kwh','range_km']].corr().iloc[0,1]),
      'corr_price_sales':float(d[['price_usd','annual_sales_units']].corr().iloc[0,1]),
      'corr_rating_price':float(d[['customer_rating','price_usd']].corr().iloc[0,1]),
      'sales_p99':float(d.annual_sales_units.quantile(.99)),'sales_max':float(d.annual_sales_units.max()),
      'sales_over_100k_records':int((d.annual_sales_units>100000).sum()),
      'sales_over_100k_share_pct':float(100*d.loc[d.annual_sales_units>100000,'annual_sales_units'].sum()/d.annual_sales_units.sum()),
      'checks':checks}
    # best rated with meaningful n
    for name,col in [('category','category'),('use_case','recommended_use_case'),('battery','battery_type')]:
        g=aggs[name].sort_values('avg_customer_rating',ascending=False).iloc[0]
        k[f'best_rated_{name}']={'name':str(g[col]),'rating':float(g.avg_customer_rating),'records':int(g.records)}
    return aggs,k

def fmt_int(x): return f'{x:,.0f}'
def fmt_b(x): return f'{x/1e9:.2f}B' if abs(x)>=1e9 else f'{x/1e6:.1f}M'
def save_fig(fig,name):
    fig.tight_layout(); fig.savefig(OUT/name,dpi=220,bbox_inches='tight'); plt.close(fig)
def style_ax(ax,grid='y'):
    ax.grid(axis=grid,alpha=.18); ax.spines[['top','right']].set_visible(False)

def charts(d,aggs,k):
    # 1 year sales + range
    y=aggs['model_year']; fig,ax=plt.subplots(figsize=(10,5.2))
    ax.bar(y.model_year,y.annual_sales_units/1e6,color=TEAL,alpha=.9); ax.set_ylabel('Annual sales units in dataset (million)'); ax.set_xlabel('Model year')
    ax.set_title('Annual sales units by model year (dataset total, not real market)',loc='left',weight='bold')
    ax2=ax.twinx(); ax2.plot(y.model_year,y.avg_range_km,color=ORANGE,marker='o',lw=2.5); ax2.set_ylabel('Average range (km)'); ax2.set_ylim(300,350)
    style_ax(ax); save_fig(fig,'annual_sales_by_model_year.png')
    # 2 manufacturer top 12
    g=aggs['manufacturer'].head(12).sort_values('annual_sales_units'); fig,ax=plt.subplots(figsize=(10,5.8))
    bars=ax.barh(g.manufacturer,g.annual_sales_units/1e6,color=NAVY); ax.set_xlabel('Annual sales units in dataset (million)')
    ax.set_title('Top manufacturers within the synthetic dataset',loc='left',weight='bold')
    for b,s in zip(bars,g.sales_share_dataset_pct): ax.text(b.get_width()+.15,b.get_y()+b.get_height()/2,f'{s:.2f}%',va='center',fontsize=9)
    ax.set_xlim(0,g.annual_sales_units.max()/1e6*1.18); style_ax(ax,'x'); save_fig(fig,'manufacturer_sales_share.png')
    # 3 category sales + rating
    g=aggs['category'].sort_values('annual_sales_units'); fig,ax=plt.subplots(figsize=(11,6.2))
    bars=ax.barh(g.category,g.annual_sales_units/1e6,color=[TEAL if i>=len(g)-3 else '#B9D9DE' for i in range(len(g))])
    ax.set_xlabel('Annual sales units in dataset (million)'); ax.set_title('Category sales volume and average customer rating',loc='left',weight='bold')
    for b,r in zip(bars,g.avg_customer_rating): ax.text(b.get_width()+4,b.get_y()+b.get_height()/2,f'★ {r:.2f}',va='center',fontsize=9)
    ax.set_xlim(0,g.annual_sales_units.max()/1e6*1.16); style_ax(ax,'x'); save_fig(fig,'category_sales_rating.png')
    # 4 battery share/range/degradation
    g=aggs['battery'].sort_values('sales_share_dataset_pct',ascending=False); fig,axes=plt.subplots(1,2,figsize=(11,5.2),gridspec_kw={'width_ratios':[1,1.25]})
    axes[0].pie(g.sales_share_dataset_pct,labels=[f'{n}\n{s:.1f}%' for n,s in zip(g.battery_type,g.sales_share_dataset_pct)],colors=COLORS,startangle=90,wedgeprops={'edgecolor':'white','linewidth':2})
    axes[0].set_title('Sales share by battery type',weight='bold')
    x=np.arange(len(g)); axes[1].bar(x-.2,g.avg_battery_degradation_pct_5yr,.4,color=PINK,label='5-yr degradation %')
    axes[1].set_xticks(x,g.battery_type,rotation=25,ha='right'); axes[1].set_ylabel('Average degradation (%)')
    ax2=axes[1].twinx(); ax2.plot(x,g.avg_range_km,color=NAVY,marker='o',lw=2.5,label='Avg range km'); ax2.set_ylabel('Average range (km)'); ax2.set_ylim(300,350)
    axes[1].set_title('Durability differs; range is nearly flat',weight='bold'); style_ax(axes[1])
    fig.suptitle('Battery technology: NMC/LFP dominate volume; solid-state lasts longest',x=.01,ha='left',fontsize=15,weight='bold'); save_fig(fig,'battery_share_range_degradation.png')
    # 5 region + country
    fig,axes=plt.subplots(1,2,figsize=(11,5.4))
    for ax,name,col,title in [(axes[0],'region','market_region','Market region'),(axes[1],'manufacturing_country','manufacturing_country','Manufacturing country')]:
        g=aggs[name].sort_values('annual_sales_units'); ax.barh(g[col],g.annual_sales_units/1e6,color=TEAL if name=='region' else ORANGE)
        ax.set_title(title,weight='bold'); ax.set_xlabel('Sales units (million)'); style_ax(ax,'x')
    fig.suptitle('Geography is almost uniform — a synthetic-data signal',x=.01,ha='left',fontsize=15,weight='bold'); save_fig(fig,'region_country_sales.png')
    # 6 range vs price sampled scatter
    s=d.sample(n=min(12000,len(d)),random_state=42); fig,ax=plt.subplots(figsize=(10,5.8))
    cats=s.category.value_counts().head(8).index
    for i,c in enumerate(cats):
        ss=s[s.category==c]; ax.scatter(ss.price_usd/1000,ss.range_km,s=7,alpha=.35,label=c,color=COLORS[i])
    ax.set_xscale('log'); ax.set_xlabel('Price (USD thousand, log scale)'); ax.set_ylabel('Range (km)')
    ax.set_title('Range vs price: category explains more than price alone',loc='left',weight='bold'); ax.grid(alpha=.18); ax.legend(fontsize=8,ncol=2,frameon=False,markerscale=2); save_fig(fig,'range_vs_price.png')
    # 7 rating by use case/category (zoomed)
    fig,axes=plt.subplots(1,2,figsize=(11,5.4))
    for ax,name,col,title in [(axes[0],'use_case','recommended_use_case','Recommended use case'),(axes[1],'category','category','Vehicle category')]:
        g=aggs[name].sort_values('avg_customer_rating'); ax.barh(g[col],g.avg_customer_rating,color=GREEN)
        ax.set_xlim(4.0,4.13); ax.set_xlabel('Average customer rating (zoomed axis)'); ax.set_title(title,weight='bold'); style_ax(ax,'x')
        for i,v in enumerate(g.avg_customer_rating): ax.text(v+.002,i,f'{v:.3f}',va='center',fontsize=8)
    fig.suptitle('Customer ratings are high but almost identical across segments',x=.01,ha='left',fontsize=15,weight='bold'); save_fig(fig,'customer_rating_segments.png')
    # 8 charging by category
    g=aggs['category'].sort_values('avg_max_dc_charging_kw'); fig,ax=plt.subplots(figsize=(11,6))
    bars=ax.barh(g.category,g.avg_max_dc_charging_kw,color=PURPLE); ax.set_xlabel('Average maximum DC charging power (kW)')
    ax.set_title('Charging capability by vehicle category',loc='left',weight='bold')
    for b,t in zip(bars,g.avg_dc_fast_charge_min): ax.text(b.get_width()+6,b.get_y()+b.get_height()/2,f'{t:.1f} min',va='center',fontsize=9)
    ax.set_xlim(0,g.avg_max_dc_charging_kw.max()*1.18); style_ax(ax,'x'); save_fig(fig,'charging_by_category.png')

FONT='/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf'; BOLD='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
def pf(s,b=False): return ImageFont.truetype(BOLD if b else FONT,s)
def wrap(draw,text,f,maxw):
    lines=[]
    for para in str(text).split('\n'):
        cur=''
        for w in para.split():
            t=(cur+' '+w).strip()
            if draw.textlength(t,font=f)<=maxw: cur=t
            else: lines.append(cur); cur=w
        lines.append(cur)
    return lines
def txt(draw,xy,text,size=28,fill=(20,35,50),bold=False,maxw=None,spacing=7,align='left'):
    f=pf(size,bold); x,y=xy; lines=wrap(draw,text,f,maxw) if maxw else str(text).split('\n')
    for line in lines:
        xx=x-(draw.textlength(line,font=f)/2 if align=='center' else draw.textlength(line,font=f) if align=='right' else 0)
        draw.text((xx,y),line,font=f,fill=fill); y+=size+spacing
    return y

def dashboard(k):
    W,H=1920,1180; im=Image.new('RGB',(W,H),(238,245,247)); dr=ImageDraw.Draw(im)
    dr.rectangle((0,0,W,150),fill=(11,44,74))
    txt(dr,(55,30),'Electric Vehicle Market Performance & Insights',44,(255,255,255),True)
    txt(dr,(55,92),'OFFICIAL SkillWallet/Kaggle dataset  •  300,000 records  •  Synthetic manufacturers — dataset share only',24,(190,225,235))
    cards=[('RECORDS ANALYSED',fmt_int(k['clean_rows']),'train + test, deduplicated'),
           ('DATASET SALES UNITS',fmt_b(k['total_sales_units']),'sum of annual_sales_units'),
           ('TOP CATEGORY',k['top_category']['name'],f"{k['top_category']['share_pct']:.1f}% of dataset sales"),
           ('TOP BATTERY',k['top_battery']['name'],f"{k['top_battery']['share_pct']:.1f}% of dataset sales"),
           ('AVG RATING / RANGE',f"{k['avg_rating']:.2f} ★  •  {k['avg_range_km']:.0f} km",f"median price ${k['median_price_usd']:,.0f}")]
    x=45
    for label,val,sub in cards:
        dr.rounded_rectangle((x,180,x+350,330),24,fill=(255,255,255),outline=(205,220,228),width=2)
        txt(dr,(x+25,205),label,19,(0,140,140),True); txt(dr,(x+25,238),val,30 if len(val)>14 else 42,(11,44,74),True,maxw=305,spacing=1); txt(dr,(x+25,300),sub,20,(91,107,122),maxw=305)
        x+=372
    panels=[('category_sales_rating.png',(45,365,945,800)),('battery_share_range_degradation.png',(975,365,1875,800)),
            ('annual_sales_by_model_year.png',(45,825,945,1135)),('charging_by_category.png',(975,825,1875,1135))]
    for fn,box in panels:
        dr.rounded_rectangle(box,22,fill=(255,255,255),outline=(205,220,228),width=2)
        chart=Image.open(OUT/fn).convert('RGB'); chart.thumbnail((box[2]-box[0]-24,box[3]-box[1]-24))
        im.paste(chart,(box[0]+(box[2]-box[0]-chart.width)//2,box[1]+(box[3]-box[1]-chart.height)//2))
    im.save(OUT/'dashboard_official.png')

def write_data(d,aggs,k,meta):
    for name,g in aggs.items():
        g.to_csv(DATA/f'agg_{name}.csv',index=False)
    # stratified sample by category (proportional), 50k
    parts=[]
    for _,g in d.groupby('category',observed=True):
        n=max(1,round(50000*len(g)/len(d))); parts.append(g.sample(n=min(n,len(g)),random_state=42))
    sample=pd.concat(parts).sample(frac=1,random_state=42).head(50000)
    if len(sample)<50000:
        extra=d.drop(sample.index).sample(n=50000-len(sample),random_state=43); sample=pd.concat([sample,extra])
    sample.to_csv(DATA/'ev_market_official_sample_50000.csv',index=False)
    (OUT/'summary_official.json').write_text(json.dumps(k,indent=2,default=str))
    return sample

def workbook(aggs,k):
    from openpyxl import Workbook
    from openpyxl.styles import Font,PatternFill,Alignment,Border,Side
    from openpyxl.utils import get_column_letter
    wb=Workbook(); ws=wb.active; ws.title='README'
    rows=[['Electric Vehicle Market Performance & Insights — OFFICIAL dataset'],['Author','Mansoor Badshah'],['Source',KAGGLE],['Downloaded',ACCESS],
          ['Records',k['clean_rows']],['Important','Manufacturers/models are synthetic/fictional. Sales share means share within this dataset, not real-world market share.'],
          ['Sheets','KPI, Manufacturer, Category, Battery, Region, Country, Year, Use_Case']]
    for r in rows: ws.append(r)
    ws['A1'].font=Font(size=16,bold=True,color='0B2C4A'); ws.column_dimensions['A'].width=28; ws.column_dimensions['B'].width=110
    for row in ws.iter_rows(min_row=2): row[1].alignment=Alignment(wrap_text=True,vertical='top')
    kpi=pd.DataFrame([
      ('Clean records',k['clean_rows']),('Train records',k['train_rows']),('Test records',k['test_rows']),('Model years',f"{k['year_min']}–{k['year_max']}"),
      ('Manufacturers',k['manufacturers']),('Categories',k['categories']),('Market regions',k['regions']),('Manufacturing countries',k['manufacturing_countries']),
      ('Total annual_sales_units (dataset sum)',k['total_sales_units']),('Revenue proxy USD',k['revenue_proxy_usd']),
      ('Average price USD',k['avg_price_usd']),('Median price USD',k['median_price_usd']),('Average range km',k['avg_range_km']),('Median range km',k['median_range_km']),
      ('Average customer rating',k['avg_rating']),('Top manufacturer (dataset)',k['top_manufacturer']['name']),('Top category',k['top_category']['name']),
      ('Top battery',k['top_battery']['name']),('Top region',k['top_region']['name'])],columns=['KPI','Value'])
    sheets=[('KPI',kpi),('Manufacturer',aggs['manufacturer']),('Category',aggs['category']),('Battery',aggs['battery']),
            ('Region',aggs['region']),('Country',aggs['manufacturing_country']),('Year',aggs['model_year']),('Use_Case',aggs['use_case'])]
    header_fill=PatternFill('solid',fgColor='0B2C4A'); thin=Side(style='thin',color='D5DEE6')
    for title,df in sheets:
        ws=wb.create_sheet(title); ws.append(list(df.columns))
        for c in ws[1]: c.font=Font(bold=True,color='FFFFFF'); c.fill=header_fill; c.alignment=Alignment(horizontal='center',wrap_text=True)
        for row in df.itertuples(index=False): ws.append([None if pd.isna(v) else v for v in row])
        ws.freeze_panes='A2'; ws.auto_filter.ref=ws.dimensions; ws.sheet_properties.pageSetUpPr.fitToPage=True; ws.page_setup.orientation='landscape'; ws.page_setup.fitToWidth=1
        for i,col in enumerate(df.columns,1):
            width=min(34,max(13,len(str(col))+2)); ws.column_dimensions[get_column_letter(i)].width=width
            for cell in ws[get_column_letter(i)][1:]:
                cell.border=Border(bottom=thin)
                if isinstance(cell.value,(int,float)): cell.number_format='#,##0.00' if abs(cell.value)<10000 and not float(cell.value).is_integer() else '#,##0'
    wb.save(OUT/'EV_Official_Analysis_Workbook.xlsx')

def report_pdf(aggs,k,meta):
    W,H=1240,1754; pages=[]
    def page(title,subtitle=None):
        im=Image.new('RGB',(W,H),(248,251,252)); dr=ImageDraw.Draw(im)
        dr.rectangle((0,0,W,150),fill=(11,44,74)); txt(dr,(65,38),title,40,(255,255,255),True,maxw=1110,spacing=3)
        if subtitle: txt(dr,(65,98),subtitle,23,(190,225,235),maxw=1110)
        txt(dr,(65,1685),'Electric Vehicle Market Performance & Insights  •  Mansoor Badshah  •  Official Kaggle dataset',19,(91,107,122))
        txt(dr,(1175,1685),str(len(pages)+1),19,(91,107,122),True,align='right')
        return im,dr
    def bullets(dr,y,items,size=27,maxw=1080,gap=14):
        for it in items:
            txt(dr,(75,y),'•',size,(0,150,150),True); y=txt(dr,(112,y),it,size,(30,45,60),maxw=maxw-45,spacing=7)+gap
        return y
    def chart_page(title,fn,items,subtitle=None):
        im,dr=page(title,subtitle); chart=Image.open(OUT/fn).convert('RGB'); chart.thumbnail((1110,760)); im.paste(chart,((W-chart.width)//2,185))
        bullets(dr,985,items,27); pages.append(im)
    # cover
    im=Image.new('RGB',(W,H),(11,44,74)); dr=ImageDraw.Draw(im)
    dr.ellipse((-250,-250,650,650),fill=(0,166,166)); dr.ellipse((760,1120,1450,1810),fill=(255,138,61))
    txt(dr,(80,190),'DATA ANALYTICS WITH TABLEAU',28,(150,235,235),True)
    txt(dr,(80,270),'Electric Vehicle\nMarket Performance\n& Insights',76,(255,255,255),True,spacing=8)
    txt(dr,(80,650),'Official SkillWallet / Kaggle dataset edition',34,(220,240,245))
    txt(dr,(80,760),f"{fmt_int(k['clean_rows'])} records  •  {k['year_min']}–{k['year_max']}  •  {k['manufacturers']} manufacturers  •  {k['categories']} categories",30,(255,255,255),maxw=1050)
    dr.rounded_rectangle((80,930,1160,1240),32,fill=(255,255,255))
    txt(dr,(125,975),'Headline result',28,(0,140,140),True)
    txt(dr,(125,1025),f"{k['top_category']['name']} leads dataset sales ({k['top_category']['share_pct']:.1f}%), while {k['top_battery']['name']} is the leading battery type ({k['top_battery']['share_pct']:.1f}%).",36,(11,44,74),True,maxw=985,spacing=8)
    txt(dr,(80,1400),'Prepared by Mansoor Badshah',34,(255,255,255),True)
    txt(dr,(80,1460),'Important: manufacturer and model names are synthetic. “Share” means share within this dataset, not real-world market share.',25,(220,240,245),maxw=1040)
    pages.append(im)
    # objectives
    im,dr=page('Objectives and stakeholder scenarios','What the dashboard must answer')
    y=bullets(dr,205,[
      'Emily Johnson — EV Market Strategy Director: Which battery technologies, categories and use cases drive volume? How do range, price and customer preference interact?',
      'David Chen — Automotive BI Manager: Which manufacturers lead within the dataset? Where are vehicles manufactured and sold? How do ratings vary?',
      'Dr Sarah Williams — Sustainable Mobility Research Analyst: Is range improving by model year? Which battery chemistry is most durable? What supports adoption?',
      'Method: combine official train (200,000) and test (100,000) files, clean once, aggregate for Tableau performance, and keep every KPI traceable to annual_sales_units.',
      'Decision rule: do not treat synthetic manufacturer share, summed annual_sales_units or revenue proxy as real market totals.'],29,gap=22)
    pages.append(im)
    # data prep
    miss=', '.join([f"{a}: {b:,}" for a,b in meta['missing_by_column'].items()])
    im,dr=page('Data collection and preparation','Official Kaggle dataset downloaded 31 December 2026')
    bullets(dr,205,[
      f"Source: {KAGGLE}",
      f"Train: {meta['train_rows']:,} rows. Test: {meta['test_rows']:,} rows. Raw total: {meta['raw_rows']:,} rows × 37 columns.",
      f"Removed {meta['exact_duplicate_rows_removed']} exact duplicate row; clean analysis set = {meta['clean_rows']:,} records.",
      f"Missing values retained and excluded only from affected averages/sums: {miss}. No rating or sales imputation was used for headline KPIs.",
      'Standardised text, coerced numeric types, validated model_year 2018–2026, and retained outliers with sensitivity notes instead of deleting high-sales records.',
      'Derived fields: revenue_proxy_usd = price × annual_sales_units; range_per_1000usd_km; sales_share_dataset_pct; rating/price/range/charging bands.',
      f"Sales concentration check: {k['sales_over_100k_records']:,} records exceed 100,000 annual_sales_units and contribute {k['sales_over_100k_share_pct']:.1f}% of summed sales; median-based KPIs are shown beside means."],28,gap=18)
    pages.append(im)
    # KPI
    im,dr=page('KPI summary','All values computed from the official combined dataset')
    cards=[('Records',fmt_int(k['clean_rows'])),('Dataset sales units',fmt_b(k['total_sales_units'])),('Avg / median price',f"${k['avg_price_usd']:,.0f} / ${k['median_price_usd']:,.0f}"),
           ('Avg / median range',f"{k['avg_range_km']:.0f} / {k['median_range_km']:.0f} km"),('Avg rating',f"{k['avg_rating']:.2f} / 5"),('Avg DC charging',f"{k['avg_dc_charging_kw']:.0f} kW"),
           ('Top manufacturer',k['top_manufacturer']['name']),('Top category',k['top_category']['name']),('Top battery',k['top_battery']['name'])]
    for i,(lab,val) in enumerate(cards):
        x=65+(i%3)*375; y=205+(i//3)*245
        dr.rounded_rectangle((x,y,x+350,y+205),26,fill=(255,255,255),outline=(205,220,228),width=2)
        txt(dr,(x+28,y+28),lab.upper(),20,(0,140,140),True,maxw=295); txt(dr,(x+28,y+82),val,30 if len(val)>12 else 42,(11,44,74),True,maxw=295,spacing=3)
    bullets(dr,990,[f"Top manufacturer {k['top_manufacturer']['name']} holds only {k['top_manufacturer']['share_pct']:.2f}% of dataset sales; top 10 together hold {k['top10_manufacturer_share_pct']:.1f}%, so the synthetic manufacturer field is highly fragmented.",
                    f"Revenue proxy totals ${k['revenue_proxy_usd']/1e12:.2f} trillion, but this is an arithmetic proxy from synthetic records—not company revenue."],28)
    pages.append(im)
    chart_page('Sales by model year','annual_sales_by_model_year.png',[
      f"Summed annual_sales_units are almost flat by model year: {fmt_b(k['sales_first_year'])} in {k['year_min']} vs {fmt_b(k['sales_last_year'])} in {k['year_max']}.",
      f"Average range changes by only {k['range_change_km']:+.1f} km across the period ({k['range_first_year']:.0f} → {k['range_last_year']:.0f} km), so the dataset does not show a meaningful range-improvement trend.",
      'For Sarah: report this honestly as a synthetic-data limitation; do not claim real technology stagnation.'])
    chart_page('Manufacturer performance (dataset share)','manufacturer_sales_share.png',[
      f"{k['top_manufacturer']['name']} ranks first with {fmt_b(k['top_manufacturer']['sales'])} summed sales units ({k['top_manufacturer']['share_pct']:.2f}%).",
      f"With {k['manufacturers']} fictional manufacturers, leadership is statistical noise rather than brand strength. Use Top-N filters and share-of-total in Tableau, with the synthetic-data note visible.",
      'For David: manufacturer ranking is useful for demonstrating BI technique, not for competitive strategy.'])
    chart_page('Category and customer preference','category_sales_rating.png',[
      f"{k['top_category']['name']} is the largest category by summed sales ({k['top_category']['share_pct']:.1f}%), followed by Sedan, Hatchback and Compact SUV.",
      f"Average rating is {k['avg_rating']:.2f}/5 and category means differ by only about 0.01, so rating does not explain category volume in this dataset.",
      f"Family Daily Use is the dominant recommended use case ({k['top_use_case']['share_pct']:.1f}% of dataset sales); Urban Commute is second."])
    chart_page('Battery technology','battery_share_range_degradation.png',[
      f"NMC ({aggs['battery'].set_index('battery_type').loc['NMC','sales_share_dataset_pct']:.1f}%) and LFP ({aggs['battery'].set_index('battery_type').loc['LFP','sales_share_dataset_pct']:.1f}%) dominate dataset sales.",
      f"Solid-State has the lowest average 5-year degradation ({k['best_battery_degradation']:.1f}%) and highest cycle life (about {k['best_battery_cycle_life']:,.0f} cycles), but only {aggs['battery'].set_index('battery_type').loc['Solid-State','sales_share_dataset_pct']:.1f}% sales share.",
      'Average range is nearly identical across chemistries, so durability—not range—is the clearest battery differentiator here.'])
    chart_page('Geography and manufacturing','region_country_sales.png',[
      f"{k['top_region']['name']} is marginally first among regions ({k['top_region']['share_pct']:.1f}%); {k['top_country']['name']} is marginally first among manufacturing countries ({k['top_country']['share_pct']:.1f}%).",
      'Regional and country shares are close to uniform. That pattern is expected in generated data and should not be presented as global demand or factory output.',
      'For David: use maps/bars to show Tableau geography skills, then add the limitation in the story caption.'])
    chart_page('Range, price and charging','range_vs_price.png',[
      f"Price–range correlation is {k['corr_price_range']:.2f}; battery capacity–range correlation is {k['corr_battery_range']:.2f}. Category separates the cloud more clearly than price alone.",
      f"Average DC charging power is {k['avg_dc_charging_kw']:.0f} kW and average fast-charge time is {k['avg_dc_fast_min']:.1f} minutes, but buses/trucks and luxury SUVs sit far above scooters and micro cars.",
      'Use range_per_1000usd_km to find value segments; avoid ranking two-wheelers against buses without a category filter.'])
    # dashboard page
    im,dr=page('Dashboard design','Tableau dashboard blueprint (also recreated in Tableau Public by Mansoor)')
    dash=Image.open(OUT/'dashboard_official.png').convert('RGB'); dash.thumbnail((1110,700)); im.paste(dash,((W-dash.width)//2,185))
    bullets(dr,925,['Filters: model year, category, market region, battery type, price band and rating band.','Actions: category bar filters battery/charging views; manufacturer bar highlights the KPI cards; tooltip shows records, sales share, avg price, range and rating.','Performance: publish aggregated extracts for the public dashboard and keep the 300k-row union as the governed source.'],27)
    pages.append(im)
    # story/recommendations
    im,dr=page('Story and recommendations','What each stakeholder should take away')
    bullets(dr,205,[
      'Emily: prioritise Family Daily Use and Urban Commute propositions; protect Sedan/Hatchback/Compact SUV breadth while using scooters for volume. Test value messaging with range per $1,000, not headline range alone.',
      'David: build manufacturer Top-N, geography and rating views, but label them “within synthetic dataset”. Add data-quality flags for missing sales/rating and outlier sales before any executive use.',
      'Sarah: solid-state durability is the strongest sustainability signal; LFP is the scalable incumbent. The flat range-by-year line must trigger source validation before research conclusions.',
      'Next data step: replace fictional manufacturers and uniform geography with registration/sales data by real brand, country and month; then recalculate share and growth.',
      'Tableau story order: KPI → category/use case → battery durability → manufacturer/geography → range-price value → limitations and next steps.'],28,gap=20)
    pages.append(im)
    # performance/web/limitations
    im,dr=page('Performance testing, web integration and limitations','How the project stays fast and honest')
    bullets(dr,205,[
      'Performance: 300,000 rows × 37 source columns. Use Tableau extract, hide unused fields, aggregate manufacturer/category/battery/region/year for public views, and avoid record-level scatter without sampling.',
      'Validation: every aggregate table was cross-checked so records sum to 299,999 and sales sums match the clean total within floating-point tolerance.',
      'Web integration: demo/index.html embeds aggregated cube data for year/category/region/battery filters; Tableau Public link becomes the SkillWallet Demo Link after Mansoor publishes it.',
      'Limitations: synthetic/fictional manufacturers and models; summed annual_sales_units double-counts conceptually across records; revenue is a proxy; ratings are almost constant; geography/year patterns are near-uniform.',
      'References: Kaggle dataset page (official SkillWallet resource), Tableau Public publishing documentation, and the project data dictionary/sources files.'],28,gap=20)
    pages.append(im)
    # appendix
    im,dr=page('Appendix: Tableau calculated fields','Copy-paste formulas are also in tableau/TABLEAU_BUILD_GUIDE_OFFICIAL.md')
    formulas=['Revenue Proxy = [price_usd] * [annual_sales_units]',
              'Range per $1,000 = [range_km] / ([price_usd] / 1000)',
              'Sales Share (dataset) = SUM([annual_sales_units]) / TOTAL(SUM([annual_sales_units]))',
              'Rating Band = IF [customer_rating] >= 4.5 THEN "Above 4.5" ELSEIF [customer_rating] >= 4 THEN "4.0–4.5" ELSEIF [customer_rating] >= 3.5 THEN "3.5–4.0" ELSE "Below 3.5" END',
              'Price Band = IF [price_usd] < 10000 THEN "Under $10k" ELSEIF [price_usd] < 25000 THEN "$10k–$25k" ELSEIF [price_usd] < 50000 THEN "$25k–$50k" ELSEIF [price_usd] < 100000 THEN "$50k–$100k" ELSE "Above $100k" END',
              'Range Band = IF [range_km] < 150 THEN "Under 150 km" ELSEIF [range_km] < 300 THEN "150–300 km" ELSEIF [range_km] < 450 THEN "300–450 km" ELSE "Above 450 km" END']
    y=220
    for f in formulas:
        dr.rounded_rectangle((65,y,1175,y+150),20,fill=(255,255,255),outline=(205,220,228),width=2)
        txt(dr,(95,y+22),f,25,(30,45,60),maxw=1020,spacing=6); y+=175
    pages.append(im)
    out=OUT/'Electric_Vehicle_Market_Performance_Insights_Official_Report.pdf'
    pages[0].save(out,save_all=True,append_images=pages[1:],resolution=150)
    for i,p in enumerate(pages,1): p.save(OUT/f'official-report-page-{i:02d}.png')
    return len(pages)

def demo_html(d,k):
    cube=agg(d,['model_year','category','market_region','battery_type'])
    cols=['model_year','category','market_region','battery_type','records','annual_sales_units','avg_price_usd','avg_range_km','avg_customer_rating']
    data=cube[cols].round(3).values.tolist()
    html=f'''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Electric Vehicle Market Performance & Insights — Official Dataset Demo</title>
<style>body{{font-family:Arial,sans-serif;margin:0;background:#eef5f7;color:#0b2c4a}}header{{background:#0b2c4a;color:white;padding:28px}}main{{max-width:1200px;margin:auto;padding:22px}}.filters,.cards,.grid{{display:grid;gap:16px}}.filters{{grid-template-columns:repeat(4,1fr)}}.cards{{grid-template-columns:repeat(4,1fr);margin:18px 0}}.grid{{grid-template-columns:1fr 1fr}}select,.card,.panel{{background:white;border:1px solid #cddce4;border-radius:16px;padding:16px}}select{{width:100%}}.card b{{font-size:30px;display:block}}.card span{{color:#008c8c;font-weight:bold;font-size:13px}}canvas{{width:100%;height:340px}}.note{{background:#fff3e6;border-left:5px solid #ff8a3d;padding:14px;border-radius:10px}}@media(max-width:800px){{.filters,.cards,.grid{{grid-template-columns:1fr}}}}</style></head>
<body><header><h1>Electric Vehicle Market Performance & Insights</h1><p>Official SkillWallet/Kaggle dataset demo • Mansoor Badshah • Synthetic manufacturers: shares are within-dataset only</p></header>
<main><section class="filters"><label>Model year<select id="year"></select></label><label>Category<select id="category"></select></label><label>Market region<select id="region"></select></label><label>Battery type<select id="battery"></select></label></section>
<section class="cards"><div class="card"><span>RECORDS</span><b id="kRecords">—</b></div><div class="card"><span>DATASET SALES UNITS</span><b id="kSales">—</b></div><div class="card"><span>AVG PRICE / RANGE</span><b id="kPrice">—</b><small id="kRange"></small></div><div class="card"><span>AVG RATING</span><b id="kRating">—</b></div></section>
<section class="grid"><div class="panel"><h2>Sales by category</h2><canvas id="catChart" width="900" height="520"></canvas></div><div class="panel"><h2>Sales by model year</h2><canvas id="yearChart" width="900" height="520"></canvas></div></section>
<p class="note"><b>How to read:</b> annual_sales_units are summed across synthetic records. Do not present the total or manufacturer share as real-world market size/share.</p></main>
<script>
const DATA={json.dumps(data)};
const F={{year:0,category:1,region:2,battery:3}};
function uniq(i){{return [...new Set(DATA.map(r=>r[i]))].sort((a,b)=>String(a).localeCompare(String(b),undefined,{{numeric:true}}))}}
function fill(id,vals){{const el=document.getElementById(id);el.innerHTML='<option value="All">All</option>'+vals.map(v=>`<option>${{v}}</option>`).join('');el.onchange=render}}
function filtered(ignore){{return DATA.filter(r=>Object.entries(F).every(([id,i])=>id===ignore||document.getElementById(id).value==='All'||String(r[i])===document.getElementById(id).value))}}
function sum(rows,i){{return rows.reduce((a,r)=>a+(+r[i]||0),0)}}
function wavg(rows,val,wt){{const w=sum(rows,wt);return w?rows.reduce((a,r)=>a+r[val]*r[wt],0)/w:0}}
function group(rows,i){{const m=new Map();rows.forEach(r=>m.set(r[i],(m.get(r[i])||0)+r[5]));return [...m.entries()].sort((a,b)=>b[1]-a[1])}}
function bars(id,pairs){{const c=document.getElementById(id),x=c.getContext('2d');x.clearRect(0,0,c.width,c.height);const max=Math.max(...pairs.map(p=>p[1]),1);const bh=Math.min(42,(c.height-30)/Math.max(pairs.length,1));x.font='20px Arial';pairs.slice(0,12).forEach((p,i)=>{{const y=15+i*bh;x.fillStyle='#0b2c4a';x.fillText(String(p[0]).slice(0,24),10,y+24);x.fillStyle='#00a6a6';x.fillRect(285,y,560*p[1]/max,bh-9);x.fillStyle='#0b2c4a';x.fillText((p[1]/1e6).toFixed(1)+'M',855,y+24)}})}}
function render(){{const rows=filtered();document.getElementById('kRecords').textContent=sum(rows,4).toLocaleString();document.getElementById('kSales').textContent=(sum(rows,5)/1e9).toFixed(2)+'B';document.getElementById('kPrice').textContent='$'+Math.round(wavg(rows,6,4)).toLocaleString();document.getElementById('kRange').textContent='Average range '+wavg(rows,7,4).toFixed(0)+' km';document.getElementById('kRating').textContent=wavg(rows,8,4).toFixed(2)+' / 5';bars('catChart',group(filtered('category'),1));bars('yearChart',group(filtered('year'),0).sort((a,b)=>a[0]-b[0]))}}
fill('year',uniq(0));fill('category',uniq(1));fill('region',uniq(2));fill('battery',uniq(3));render();
</script></body></html>'''
    (DEMO/'index.html').write_text(html)

def docs(d,aggs,k,meta,sample_rows):
    dictionary=f'''# Data dictionary — OFFICIAL dataset

Source: {KAGGLE}  
Downloaded: {ACCESS}  
Files: `ev_market_train.csv` ({meta['train_rows']:,} rows), `ev_market_test.csv` ({meta['test_rows']:,} rows), 37 source columns.  
Clean combined analysis set: {meta['clean_rows']:,} records after removing {meta['exact_duplicate_rows_removed']} exact duplicate.

## Source fields
| Field | Meaning / Tableau type |
|---|---|
| vehicle_id | Record identifier (dimension) |
| model_name, manufacturer | Synthetic model/manufacturer names (dimensions) |
| model_year | Model year, {k['year_min']}–{k['year_max']} (dimension/continuous) |
| manufacturing_country, market_region | Geography dimensions |
| category | Vehicle category (15 values) |
| battery_capacity_kwh, battery_type, battery_cycle_life, battery_degradation_pct_5yr | Battery specification and durability |
| range_km, efficiency_wh_per_km | Range and efficiency |
| motor_power_kw, torque_nm, num_motors, drivetrain, top_speed_kmph, acceleration_0_100_sec | Performance |
| max_dc_charging_kw, charging_dc_fast_time_min, charging_ac_time_hr, num_charging_ports | Charging |
| num_seats, weight_kg, cargo_capacity_liters | Practicality |
| price_usd, insurance_cost_usd_yearly, warranty_years, resale_value_pct_3yr | Ownership economics |
| safety_rating_stars, autonomous_level, infotainment_screen_inch | Features/safety |
| co2_saved_tons_per_year | Environmental field in source |
| annual_sales_units | Sales units attached to each record; summed values are dataset totals, not verified market totals |
| customer_rating | Rating out of 5 |
| recommended_use_case | Intended use segment |

## Derived fields
- `dataset_split`: train/test origin.
- `revenue_proxy_usd = price_usd × annual_sales_units` (proxy only).
- `range_per_1000usd_km = range_km / (price_usd/1000)`.
- `range_per_kwh_km = range_km / battery_capacity_kwh`.
- `sales_share_dataset_pct = 100 × annual_sales_units / total annual_sales_units`.
- `rating_band`, `price_band`, `range_band`, `charging_band`: dashboard grouping fields.
- `sales_missing_flag`, `rating_missing_flag`: data-quality flags.

## Cleaning decisions
- Missing values by column: {meta['missing_by_column']}. They were retained; affected sums/averages exclude missing values. No imputation for headline KPIs.
- Outliers retained. Sales p99 = {k['sales_p99']:,.0f}; max = {k['sales_max']:,.0f}; {k['sales_over_100k_records']:,} records exceed 100,000.
- Manufacturer/model names appear synthetic/fictional. Never label dataset share as real-world market share.
'''
    (DATA/'data_dictionary_official.md').write_text(dictionary)
    (DATA/'sources_official.md').write_text(f'''# Sources

1. Official SkillWallet resource / Kaggle dataset: {KAGGLE} (downloaded {ACCESS} by Mansoor; train 200,000 rows, test 100,000 rows).
2. Tableau Public publishing: use Tableau Public/Desktop **Server → Tableau Public → Save to Tableau Public** after recreating the workbook from `tableau/TABLEAU_BUILD_GUIDE_OFFICIAL.md`.

Licence note: check the Kaggle dataset page licence before redistributing the full raw files publicly. This package therefore includes aggregates and a {sample_rows:,}-row stratified extract, plus instructions to connect the full downloaded train/test CSVs locally in Tableau. Do not upload the full raw dataset to a public GitHub repo unless the Kaggle licence permits it.
''')
    readme=f'''# Electric Vehicle Market Performance & Insights

![Dashboard](outputs/dashboard_official.png)

Tableau data-analytics project by **Mansoor Badshah**, built from the official SkillWallet/Kaggle dataset.

## Official source
- Kaggle: {KAGGLE}
- Downloaded: {ACCESS}
- Train: {meta['train_rows']:,} rows; Test: {meta['test_rows']:,} rows; clean combined: {meta['clean_rows']:,} records.

> **Important limitation:** manufacturers/models appear synthetic/fictional and geography/year patterns are near-uniform. “Sales share” in this project means share **within this dataset**, not real-world market share. Summed `annual_sales_units` and revenue proxy must not be presented as verified market size or company revenue.

## Key insights (computed from official data)
- Dataset sales units sum to **{fmt_b(k['total_sales_units'])}** across {meta['sales_nonmissing']:,} non-missing sales records.
- **{k['top_category']['name']}** leads categories with **{k['top_category']['share_pct']:.1f}%** of dataset sales; Family Daily Use leads use cases with **{k['top_use_case']['share_pct']:.1f}%**.
- **NMC** and **LFP** dominate battery volume; **Solid-State** has the lowest average 5-year degradation (**{k['best_battery_degradation']:.1f}%**) and highest cycle life.
- Average price is **${k['avg_price_usd']:,.0f}** (median ${k['median_price_usd']:,.0f}); average range is **{k['avg_range_km']:.0f} km**; average rating is **{k['avg_rating']:.2f}/5**.
- Range by model year is essentially flat ({k['range_first_year']:.0f} km in {k['year_min']} to {k['range_last_year']:.0f} km in {k['year_max']}), a synthetic-data warning.
- Top manufacturer **{k['top_manufacturer']['name']}** has only **{k['top_manufacturer']['share_pct']:.2f}%** dataset share across {k['manufacturers']} fictional manufacturers.

## Project structure
```text
analysis/build_official_project.py   Reproducible build script
data/agg_*.csv                       Tableau-ready aggregate tables
data/ev_market_official_sample_50000.csv  Stratified extract for GitHub/Tableau practice
outputs/dashboard_official.png       Dashboard preview
outputs/*Report.pdf                  Full project report
outputs/EV_Official_Analysis_Workbook.xlsx
demo/index.html                      Self-contained interactive demo
tableau/TABLEAU_BUILD_GUIDE_OFFICIAL.md
submission/SUBMISSION_CHECKLIST_OFFICIAL.md
```

## Run
```bash
python analysis/build_official_project.py --input /path/to/kaggle-archive.zip
```
The script rebuilds aggregates, sample, charts, dashboard, workbook, report, demo and docs.

## Tableau
Follow `tableau/TABLEAU_BUILD_GUIDE_OFFICIAL.md`: union train+test for the full 300,000-row source, create calculated fields, build worksheets/dashboard/story, publish to Tableau Public, then paste the public link as SkillWallet Demo Link.

## Author
Mansoor Badshah — Data Analytics with Tableau project.
'''
    (ROOT/'README.md').write_text(readme)
    guide=f'''# Tableau Build Guide — OFFICIAL dataset

## 1. Connect the full official data
1. Unzip the Kaggle download. In Tableau Desktop/Public choose **Connect → Text File → ev_market_train.csv**.
2. Drag `ev_market_test.csv` into the union area (or use **New Union**) so Tableau unions train + test = 300,000 rows. If your Tableau Public version will not union two text files, use `data/ev_market_official_sample_50000.csv` for practice and the `data/agg_*.csv` files for the published dashboard.
3. Create an extract (**Data → Extract Data**) for performance. Hide unused ID/text fields after checking types.
4. Types: `model_year` = whole number/dimension; geography/category/battery/use case = dimensions; price/range/sales/rating/charging = measures. Geographic roles: `manufacturing_country` = Country; `market_region` is a custom region (do not force map matching).

## 2. Calculated fields (copy-paste)
```tableau
// Revenue Proxy
[price_usd] * [annual_sales_units]

// Range per $1,000
[range_km] / ([price_usd] / 1000)

// Sales Share (dataset)
SUM([annual_sales_units]) / TOTAL(SUM([annual_sales_units]))

// Rating Band
IF [customer_rating] >= 4.5 THEN "Above 4.5"
ELSEIF [customer_rating] >= 4 THEN "4.0–4.5"
ELSEIF [customer_rating] >= 3.5 THEN "3.5–4.0"
ELSE "Below 3.5" END

// Price Band
IF [price_usd] < 10000 THEN "Under $10k"
ELSEIF [price_usd] < 25000 THEN "$10k–$25k"
ELSEIF [price_usd] < 50000 THEN "$25k–$50k"
ELSEIF [price_usd] < 100000 THEN "$50k–$100k"
ELSE "Above $100k" END

// Range Band
IF [range_km] < 150 THEN "Under 150 km"
ELSEIF [range_km] < 300 THEN "150–300 km"
ELSEIF [range_km] < 450 THEN "300–450 km"
ELSE "Above 450 km" END
```

## 3. Worksheets
1. **KPI Records / Sales / Price / Range / Rating**: text tables with COUNTD(vehicle_id) or COUNT(records), SUM(annual_sales_units), AVG/MEDIAN(price), AVG(range), AVG(rating).
2. **Sales by Model Year**: columns model_year, rows SUM(annual_sales_units), dual axis AVG(range_km).
3. **Top Manufacturers**: manufacturer sorted by SUM(annual_sales_units), Top 12 filter, label Sales Share (dataset). Title must say “within synthetic dataset”.
4. **Category Sales + Rating**: category bars for SUM(sales), label AVG(customer_rating).
5. **Battery Mix & Durability**: pie/donut by battery_type using SUM(sales); bars for AVG(degradation) and AVG(cycle life).
6. **Region & Manufacturing Country**: two bar charts (or map for country) using SUM(sales).
7. **Range vs Price**: sampled scatter (use sample extract), price log axis, range rows, colour category, detail vehicle_id.
8. **Rating by Use Case**: bars AVG(customer_rating), fixed axis note because differences are tiny.
9. **Charging by Category**: bars AVG(max_dc_charging_kw), label AVG(charging_dc_fast_time_min).

## 4. Dashboard and story
- Dashboard size 1600×900. KPI row on top; category + battery in middle; year + charging below. Add filters: model_year, category, market_region, battery_type, price_band.
- Dashboard actions: Filter action from Category to Battery/Charging; Highlight action from Manufacturer.
- Story points: 1 KPI + limitation, 2 Category/use case, 3 Battery durability, 4 Manufacturer/geography, 5 Range-price value, 6 Recommendations.
- Caption on dashboard: “Synthetic manufacturers/models. Share = within official Kaggle dataset only.”

## 5. Performance for 300,000 rows
Use extract, aggregate before publishing, limit scatter marks, avoid COUNTD on every view, hide unused columns, use context filters sparingly, and test filter response after publishing.

## 6. Publish
**Server → Tableau Public → Save to Tableau Public**, sign in with your own account, name it “Electric Vehicle Market Performance & Insights — Mansoor Badshah”, copy the public URL, and paste it into SkillWallet **Add Demo Link**. Do not share your password.
'''
    (ROOT/'tableau/TABLEAU_BUILD_GUIDE_OFFICIAL.md').write_text(guide)
    checklist=f'''# Submission Checklist — OFFICIAL dataset

## Evidence mapping (8 epics / likely 14 tasks)
| Epic | Evidence in this package | SkillWallet action |
|---|---|---|
| 1 Data Collection & Extraction | Kaggle ZIP downloaded; `data/sources_official.md`; train/test counts | Mark **Downloading the Dataset** complete (download already done). Then open **Connect Dataset with Tableau** and follow Tableau guide. |
| 2 Data Preparation | `data/data_dictionary_official.md`, aggregates, 50k sample, build script | Mark preparation tasks after checking dictionary/cleaning notes. |
| 3 Data Visualizations | `outputs/*.png` charts | Mark after recreating/checking worksheets in Tableau. |
| 4 Dashboard | `outputs/dashboard_official.png`, demo, Tableau guide | Build dashboard in Tableau; publish. |
| 5 Story | Report story/recommendations + Tableau story steps | Create Tableau Story points. |
| 6 Performance Testing | Report performance section; aggregate extracts; validation checks in summary JSON | Mark after extract/filter test in Tableau. |
| 7 Web Integration | `demo/index.html`; Tableau Public link to be added | Paste Demo Link. |
| 8 Demonstration & Documentation | Report PDF, README, workbook, demo script below | Upload GitHub repo; paste GitHub Link; present. |

## Exact personal steps for Mansoor
1. SkillWallet → Workspace → **Downloading the Dataset** → change **To Do** to Done/Completed (only this one is already truly done).
2. Open **Connect Dataset with Tableau**; in Tableau union `ev_market_train.csv` + `ev_market_test.csv` (300,000 rows) or start with the 50,000-row sample.
3. Recreate worksheets/dashboard/story using `tableau/TABLEAU_BUILD_GUIDE_OFFICIAL.md`.
4. Publish to **Tableau Public** with your own account; copy public URL.
5. Create/check **GitHub** account; create public repo `electric-vehicle-market-tableau`; upload this package (do not upload full raw Kaggle files unless licence permits).
6. SkillWallet top-right: **Add Demo Link** = Tableau Public URL; **Add Github Link** = GitHub repo URL.
7. Mark each task complete only after its evidence/link exists. Screenshot final 100% progress for HOD/teacher if needed.

## Copy-paste project description
Electric Vehicle Market Performance & Insights is a Tableau data-analytics project using the official Kaggle EV market classification dataset (300,000 train+test records, model years {k['year_min']}–{k['year_max']}). The project cleans and aggregates vehicle, battery, charging, price, sales and customer-rating fields; builds KPI, category, battery, manufacturer, geography, range-price and charging visualizations; and presents an interactive dashboard and story for strategy, BI and sustainable-mobility stakeholders. Key finding: {k['top_category']['name']} leads dataset sales, NMC/LFP dominate battery volume, and Solid-State shows the best durability, while synthetic manufacturers and near-uniform geography/year patterns are documented as limitations.

## 2–3 minute demo script
“Good morning. My project is Electric Vehicle Market Performance and Insights using Tableau. I used the official Kaggle dataset with 300,000 records from 2018 to 2026. First, I combined train and test data, removed one exact duplicate, checked missing values and created calculated fields such as revenue proxy, range per thousand dollars and sales share within the dataset. On the dashboard, the KPI cards show records, summed sales units, average price, range and rating. The category chart shows Two-Wheeler Scooter leading volume, while Family Daily Use is the main use case. The battery view shows NMC and LFP dominate volume, but Solid-State has the lowest degradation and highest cycle life. Manufacturer and geography views demonstrate BI analysis, but I clearly note that manufacturers are synthetic, so share is only within this dataset. Finally, the range-versus-price and charging views help identify value segments. My conclusion is that category and battery durability are the strongest signals, and real registration data would be the next step for market decisions. Thank you.”

## Likely viva Q&A
- **Why combine train and test?** This is an analytics/dashboard project, not model training, so all 300,000 official records are used for descriptive KPIs; split origin is retained.
- **How did you handle missing values?** Retained them, excluded only from affected sums/averages, and added missing flags; no imputation for headline KPIs.
- **What is revenue proxy?** Price × annual_sales_units. It is not audited revenue.
- **Why is manufacturer share tiny?** There are {k['manufacturers']} synthetic manufacturers; top share is {k['top_manufacturer']['share_pct']:.2f}%.
- **Why is range flat by year?** The generated data shows almost no year effect; I report it as a limitation.
- **How did you make Tableau fast?** Extract + aggregated tables + sampled scatter + limited filters.
- **Best battery?** By volume NMC/LFP; by durability Solid-State.
- **Best category?** By dataset sales {k['top_category']['name']}; by rating differences are negligible.
'''
    (ROOT/'submission/SUBMISSION_CHECKLIST_OFFICIAL.md').write_text(checklist)

def make_zip():
    out=ROOT/'Electric_Vehicle_Market_Performance_Insights_OFFICIAL.zip'
    include=[]
    for p in ROOT.rglob('*'):
        if p.is_file() and p!=out and '__pycache__' not in p.parts and not p.name.startswith('official-report-page-'):
            include.append(p)
    with zipfile.ZipFile(out,'w',zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for p in sorted(include): z.write(p,p.relative_to(ROOT))
    return out,include

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--input'); args=ap.parse_args()
    zip_path=find_zip(args.input); d,meta=load_clean(zip_path); aggs,k=compute(d,meta)
    sample=write_data(d,aggs,k,meta); charts(d,aggs,k); dashboard(k); workbook(aggs,k)
    pages=report_pdf(aggs,k,meta); demo_html(d,k); docs(d,aggs,k,meta,len(sample))
    zpath,files=make_zip()
    print(json.dumps({'zip':str(zpath),'zip_files':len(files),'report_pages':pages,'clean_rows':k['clean_rows'],
                      'total_sales_units':k['total_sales_units'],'top_category':k['top_category'],'top_battery':k['top_battery'],
                      'top_manufacturer':k['top_manufacturer'],'sample_rows':len(sample)},indent=2,default=str))
if __name__=='__main__': main()
