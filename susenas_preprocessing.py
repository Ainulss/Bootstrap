#susenas_preprocessing_baseline

import dbfread
import pandas as pd
import numpy as np
from functools import reduce
import torch
import warnings
warnings.filterwarnings("ignore")
import argparse



def compute_decile_ranks(predictions):
    """
    Compute decile ranks for the given predictions.
    
    Args:
        predictions (tensor): Predicted expenditures.
    
    Returns:
        tensor: Decile ranks.
    """
    # Get the sorted indices of predictions
    sorted_indices = np.argsort(predictions)
    
    # Compute decile ranks
    ranks = np.empty_like(predictions)
    num_samples = len(predictions)
    decile_size = num_samples // 10
    
    for i in range(10):
        start_idx = i * decile_size
        end_idx = (i + 1) * decile_size if i < 9 else num_samples
        ranks[sorted_indices[start_idx:end_idx]] = i
    
    return ranks


if __name__ == '__main__':
	parser = argparse.ArgumentParser()
	parser.add_argument('--dirpath', type=str, help="path to the directory of file")
	parser.add_argument('--filename', type=str, help="merged susenas' household and invidual data")
	parser.add_argument('--fileyear', type=int, help="year of susenas data")

	args = parser.parse_args()
	path = args.dirpath
	filesusenas = args.filename
	year = args.fileyear
	if year==2023 or year==2024:
		df = pd.read_csv(path+filesusenas)
		# df = pd.read_csv(path+filesusenas, sep=";")
	else:
		df = pd.read_csv(path+filesusenas)

	if year==2023:
		df['R705'] = [float(str(i).replace(" ", "1")) for i in df['R705']]
		df['R705'] = df['R705'].astype("int")
		df['R614'] = [float(str(i).replace(" ", "25")) for i in df['R614']]
		df['R614'] = df['R614'].astype("int")
		df['R1004'] = [float(str(i).replace(" ", "4")) for i in df['R1004']]
		df['R1004'] = df['R1004'].astype("int")
		df['R1006'] = [float(str(i).replace(" ", "4")) for i in df['R1006']]
		df['R1006'] = df['R1006'].astype("int")
		df['R1008'] = [float(str(i).replace(" ", "4")) for i in df['R1008']]
		df['R1008'] = df['R1008'].astype("int")
		df['R1009'] = [float(str(i).replace(" ", "8")) for i in df['R1009']]
		df['R1009'] = df['R1009'].astype("int")
		df['R1007'] = [float(str(i).replace(" ", "8")) for i in df['R1007']]
		df['R1007'] = df['R1007'].astype("int")
		df['R1005'] = [float(str(i).replace(" ", "8")) for i in df['R1005']]
		df['R1005'] = df['R1005'].astype("int")
		df['R1816B1'] = [float(str(i).replace(" ", "1")) for i in df['R1816B1']]
		df['R1816B1'] = df['R1816B1'].astype("int")
	elif year==2024:
		df['R1004'] = [float(str(i).replace(" ", "4")) for i in df['R1004']]
		df['R1004'] = df['R1004'].astype("int")
		df['R1006'] = [float(str(i).replace(" ", "4")) for i in df['R1006']]
		df['R1006'] = df['R1006'].astype("int")
		df['R1008'] = [float(str(i).replace(" ", "4")) for i in df['R1008']]
		df['R1008'] = df['R1008'].astype("int")
		df['R1005'] = [float(str(i).replace(" ", "8")) for i in df['R1005']]
		df['R1005'] = df['R1005'].astype("int")
		df['R1007'] = [float(str(i).replace(" ", "8")) for i in df['R1007']]
		df['R1007'] = df['R1007'].astype("int")
		df['R1009'] = [float(str(i).replace(" ", "8")) for i in df['R1009']]
		df['R1009'] = df['R1009'].astype("int")
		df['R614'] = [float(str(i).replace(" ", "3")) for i in df['R614']]
		df['R614'] = df['R614'].astype("int")
		df['R705'] = [float(str(i).replace(" ", "1")) for i in df['R705']]
		df['R705'] = df['R705'].astype("int")
		df['R706'] = [float(str(i).replace(" ", "1")) for i in df['R706']]
		df['R706'] = df['R706'].astype("int")
		df['R1816B1'] = [float(str(i).replace(" ", "1")) for i in df['R1816B1']]
		df['R1816B1'] = df['R1816B1'].astype("int")

	df.loc[df['R404']==1,'marriage'] = 'h_notmarried'
	df.loc[df['R404']==2,'marriage'] = 'h_married'
	df.loc[df['R404']==3,'marriage'] = 'h_divorced'
	df.loc[df['R404']==4,'marriage'] = 'h_widowed'
	df['marriage'] = pd.Categorical(df['marriage'], categories=['h_notmarried', 'h_married', 'h_divorced', 'h_widowed'])
	marriage = pd.DataFrame(df[['R404', 'marriage', 'URUT']].groupby(['URUT','marriage']).count().sort_values(['URUT','marriage'])).reset_index()
	marriage_wide = marriage.pivot(index='URUT', columns='marriage', values='R404').reset_index()

	# GENDER & UMUR
	df.loc[df['R405']==1,'gender'] = 'h_nmale'
	df.loc[df['R405']==2,'gender'] = 'h_nfemale'
	df.loc[df['R407']<=4,'age'] = 'h_nage04'
	df.loc[(df['R407']>4) & (df['R407']<=19),'age'] = 'h_nage519'
	df.loc[(df['R407']>19) & (df['R407']<=64),'age'] = 'h_nage2064'
	df.loc[df['R407']>64,'age'] = 'h_nage65up'
	df['age'] = pd.Categorical(df['age'], categories=['h_nage04', 'h_nage519', 'h_nage2064', 'h_nage65up'])
	df['gender'] = pd.Categorical(df['gender'], categories=['h_nmale', 'h_nfemale'])
	umur = pd.DataFrame(df[['R407', 'age', 'URUT']].groupby(['URUT','age']).count().sort_values(['URUT','age'])).reset_index()
	umur_wide = umur.pivot(index='URUT', columns='age', values='R407').reset_index()
	gender = pd.DataFrame(df[['R405', 'gender', 'URUT']].groupby(['URUT','gender']).count().sort_values(['URUT','gender'])).reset_index()
	gender_wide = gender.pivot(index='URUT', columns='gender', values='R405').reset_index()
	gender_wide['h_nmale'] = gender_wide['h_nmale'].fillna(0)
	gender_wide['h_nfemale'] = gender_wide['h_nfemale'].fillna(0)
	umur_gender = umur_wide.merge(gender_wide, how='inner', on='URUT')
	umur_gender['h_hhcount'] = umur_gender['h_nage04']+umur_gender['h_nage519']+umur_gender['h_nage2064']+umur_gender['h_nage65up']
	umur_gender['h_nfemale'] = umur_gender['h_nfemale'].astype('int')
	umur_gender['h_nmale'] = umur_gender['h_nmale'].astype('int')
	print("preprocessing umur and gender done")

	# PENDIDIKAN TERTINGGI
	df['R614'] = df['R614'].fillna(25)
	df['R614'] = df['R614'].astype('int')
	df.loc[df['R614']<=5,'ijazah'] = 'h_ngrad_sd'
	df.loc[(df['R614']>5) & (df['R614']<=10),'ijazah'] = 'h_ngrad_smp'
	df.loc[(df['R614']>10) & (df['R614']<=17),'ijazah'] = 'h_ngrad_sma'
	df.loc[df['R614'].isin([18, 19]),'ijazah'] = 'h_ngrad_d'
	df.loc[df['R614'].isin([20, 21, 22, 23, 24]),'ijazah'] = 'h_ngrad_s'
	df.loc[df['R614']==25,'ijazah'] = 'h_notgrad'
	df['ijazah'] = pd.Categorical(df['ijazah'], 
	                                categories=['h_ngrad_sd', 'h_ngrad_smp', 'h_ngrad_sma', 'h_ngrad_d', 'h_ngrad_s', 'h_notgrad'])
	ijazah = pd.DataFrame(df[['R614', 'ijazah', 'URUT']].groupby(['URUT','ijazah']).count().sort_values(['URUT','ijazah'])).reset_index()
	ijazah_wide = ijazah.pivot(index='URUT', columns='ijazah', values='R614').reset_index()
	umur_gender_ijazah = umur_gender.merge(ijazah_wide, on='URUT', how='inner')

	umur_gender_ijazah['h_ngrad_sd'] = umur_gender_ijazah['h_ngrad_sd'] / umur_gender_ijazah['h_hhcount']
	umur_gender_ijazah['h_ngrad_smp'] = umur_gender_ijazah['h_ngrad_smp'] / umur_gender_ijazah['h_hhcount']
	umur_gender_ijazah['h_ngrad_sma'] = umur_gender_ijazah['h_ngrad_sma'] / umur_gender_ijazah['h_hhcount']
	umur_gender_ijazah['h_ngrad_d'] = umur_gender_ijazah['h_ngrad_d'] / umur_gender_ijazah['h_hhcount']
	umur_gender_ijazah['h_ngrad_s'] = umur_gender_ijazah['h_ngrad_s'] / umur_gender_ijazah['h_hhcount']
	umur_gender_ijazah['h_notgrad'] = umur_gender_ijazah['h_notgrad'] / umur_gender_ijazah['h_hhcount']
	#print(umur_gender_ijazah.head())
	print("preprocessing ijazah tertinggi done")

	# BELUM
	df.loc[(df['R705']<=6) & (df['R706']==1),'sector'] = 'h_sec1_stat1'
	df.loc[(df['R705']<=6) & (df['R706']==2),'sector'] = 'h_sec1_stat2'
	df.loc[(df['R705']<=6) & (df['R706']==3),'sector'] = 'h_sec1_stat3'
	df.loc[(df['R705']<=6) & (df['R706'].isin([4,5])),'sector'] = 'h_sec1_stat4'
	df.loc[(df['R705']<=6) & (df['R706'].isin([6,7])),'sector'] = 'h_sec1_stat5'
	df.loc[(df['R705']<=6) & (df['R706']==8),'sector'] = 'h_sec1_stat6'

	df.loc[(df['R705'].isin([7,8,9,11])) & (df['R706']==1),'sector'] = 'h_sec2_stat1'
	df.loc[(df['R705'].isin([7,8,9,11])) & (df['R706']==2),'sector'] = 'h_sec2_stat2'
	df.loc[(df['R705'].isin([7,8,9,11])) & (df['R706']==3),'sector'] = 'h_sec2_stat3'
	df.loc[(df['R705'].isin([7,8,9,11])) & (df['R706'].isin([4,5])),'sector'] = 'h_sec2_stat4'
	df.loc[(df['R705'].isin([7,8,9,11])) & (df['R706'].isin([6,7])),'sector'] = 'h_sec2_stat5'
	df.loc[(df['R705'].isin([7,8,9,11])) & (df['R706']==8),'sector'] = 'h_sec2_stat6'

	df.loc[(df['R705']>=12)| (df['R705']>=10) & (df['R706']==1),'sector'] = 'h_sec3_stat1'
	df.loc[(df['R705']>=12)| (df['R705']>=10) & (df['R706']==2),'sector'] = 'h_sec3_stat2'
	df.loc[(df['R705']>=12)| (df['R705']>=10) & (df['R706']==3),'sector'] = 'h_sec3_stat3'
	df.loc[(df['R705']>=12)| (df['R705']>=10) & (df['R706'].isin([4,5])),'sector'] = 'h_sec3_stat4'
	df.loc[(df['R705']>=12)| (df['R705']>=10) & (df['R706'].isin([6,7])),'sector'] = 'h_sec3_stat5'
	df.loc[(df['R705']>=12)| (df['R705']>=10) & (df['R706']==8),'sector'] = 'h_sec3_stat6'
	df['sector'] = pd.Categorical(df['sector'], 
	                                  categories=['h_sec1_stat1', 'h_sec1_stat2', 'h_sec1_stat3', 
	                                              'h_sec1_stat4', 'h_sec1_stat5', 'h_sec1_stat6',
	                                              'h_sec2_stat1', 'h_sec2_stat2', 'h_sec2_stat3', 
	                                              'h_sec2_stat4', 'h_sec2_stat5', 'h_sec2_stat6',
	                                              'h_sec3_stat1', 'h_sec3_stat2', 'h_sec3_stat3',
	                                              'h_sec3_stat4', 'h_sec3_stat5', 'h_sec3_stat6'])
	sector = pd.DataFrame(df[['R707', 'sector', 'URUT']].groupby(['URUT','sector']).count().sort_values(['URUT','sector'])).reset_index()
	sector_wide = sector.pivot(index='URUT', columns='sector', values='R707').reset_index()
	print("preprocessing job sector and status done")

	# BELUM
	df.loc[df['R1002']==1,'melihat'] = 'h_melihat1'
	df.loc[df['R1002']==2,'melihat'] = 'h_melihat2'
	df.loc[df['R1002']==3,'melihat'] = 'h_melihat3'
	df['melihat'] = pd.Categorical(df['melihat'], 
	                                 categories=['h_melihat1', 'h_melihat2', 'h_melihat3'])
	melihat = pd.DataFrame(df[['R1002', 'melihat', 'URUT']].groupby(['URUT','melihat']).count().sort_values(['URUT','melihat'])).reset_index()
	melihat_wide = melihat.pivot(index='URUT', columns='melihat', values='R1002').reset_index()
	print("preprocessing disabilitas melihat done")

	df.loc[df['R1003']==5,'mendengar'] = 'h_mendengar1'
	df.loc[df['R1003']==6,'mendengar'] = 'h_mendengar2'
	df.loc[df['R1003']==7,'mendengar'] = 'h_mendengar3'
	df['mendengar'] = pd.Categorical(df['mendengar'], 
	                                 categories=['h_mendengar1', 'h_mendengar2', 'h_mendengar3'])
	mendengar = pd.DataFrame(df[['R1003', 'mendengar', 'URUT']].groupby(['URUT','mendengar']).count().sort_values(['URUT','mendengar'])).reset_index()
	mendengar_wide = mendengar.pivot(index='URUT', columns='mendengar', values='R1003').reset_index()
	print("preprocessing disabilitas mendengar done")

	df.loc[df['R1004']==1,'berjalan'] = 'h_berjalan1'
	df.loc[df['R1004']==2,'berjalan'] = 'h_berjalan2'
	df.loc[df['R1004']==3,'berjalan'] = 'h_berjalan3'
	df['berjalan'] = pd.Categorical(df['berjalan'], 
	                                 categories=['h_berjalan1', 'h_berjalan2', 'h_berjalan3'])
	berjalan = pd.DataFrame(df[['R1004', 'berjalan', 'URUT']].groupby(['URUT','berjalan']).count().sort_values(['URUT','berjalan'])).reset_index()
	berjalan_wide = berjalan.pivot(index='URUT', columns='berjalan', values='R1004').reset_index()
	#berjalan_wide.head()
	print("preprocessing disabilitas berjalan done")

	df.loc[df['R1005']==5,'menggerakkan'] = 'h_menggerakkan1'
	df.loc[df['R1005']==6,'menggerakkan'] = 'h_menggerakkan2'
	df.loc[df['R1005']==7,'menggerakkan'] = 'h_menggerakkan3'
	df['menggerakkan'] = pd.Categorical(df['menggerakkan'], 
	                                 categories=['h_menggerakkan1', 'h_menggerakkan2', 'h_menggerakkan3'])
	menggerakkan = pd.DataFrame(df[['R1005', 'menggerakkan', 'URUT']].groupby(['URUT','menggerakkan']).count().sort_values(['URUT','menggerakkan'])).reset_index()
	menggerakkan_wide = menggerakkan.pivot(index='URUT', columns='menggerakkan', values='R1005').reset_index()
	#menggerakkan_wide.head()
	print("preprocessing disabilitas menggerakkan tangan done")

	df.loc[df['R1007']==5,'perilaku'] = 'h_perilaku1'
	df.loc[df['R1007']==6,'perilaku'] = 'h_perilaku2'
	df.loc[df['R1007']==7,'perilaku'] = 'h_perilaku3'
	df['perilaku'] = pd.Categorical(df['perilaku'], 
	                                 categories=['h_perilaku1', 'h_perilaku2', 'h_perilaku3'])
	perilaku = pd.DataFrame(df[['R1007', 'perilaku', 'URUT']].groupby(['URUT','perilaku']).count().sort_values(['URUT','perilaku'])).reset_index()
	perilaku_wide = perilaku.pivot(index='URUT', columns='perilaku', values='R1007').reset_index()
	#perilaku_wide.head()
	print("preprocessing disabilitas perilaku done")

	df.loc[df['R1008']==1,'komunikasi'] = 'h_komunikasi1'
	df.loc[df['R1008']==2,'komunikasi'] = 'h_komunikasi2'
	df.loc[df['R1008']==3,'komunikasi'] = 'h_komunikasi3'
	df['komunikasi'] = pd.Categorical(df['komunikasi'], 
	                                 categories=['h_komunikasi1', 'h_komunikasi2', 'h_komunikasi3'])
	komunikasi = pd.DataFrame(df[['R1008', 'komunikasi', 'URUT']].groupby(['URUT','komunikasi']).count().sort_values(['URUT','komunikasi'])).reset_index()
	komunikasi_wide = komunikasi.pivot(index='URUT', columns='komunikasi', values='R1008').reset_index()
	#komunikasi_wide.head()
	print("preprocessing disabilitas komunikasi done")

	df.loc[df['R1009']==5,'mengurus'] = 'h_mengurus1'
	df.loc[df['R1009']==6,'mengurus'] = 'h_mengurus2'
	df.loc[df['R1009']==7,'mengurus'] = 'h_mengurus3'
	df['mengurus'] = pd.Categorical(df['mengurus'], 
	                                 categories=['h_mengurus1', 'h_mengurus2', 'h_mengurus3'])
	mengurus = pd.DataFrame(df[['R1009', 'mengurus', 'URUT']].groupby(['URUT','mengurus']).count().sort_values(['URUT','mengurus'])).reset_index()
	mengurus_wide = mengurus.pivot(index='URUT', columns='mengurus', values='R1009').reset_index()
	#mengurus_wide.head()
	print("preprocessing disabilitas mengurus diri done")

	df.loc[df['R1006']==1,'konsentrasi'] = 'h_konsentrasi1'
	df.loc[df['R1006']==2,'konsentrasi'] = 'h_konsentrasi2'
	df.loc[df['R1006']==3,'konsentrasi'] = 'h_konsentrasi3'
	df['konsentrasi'] = pd.Categorical(df['konsentrasi'], 
	                                 categories=['h_konsentrasi1', 'h_konsentrasi2', 'h_konsentrasi3'])
	konsentrasi = pd.DataFrame(df[['R1006', 'konsentrasi', 'URUT']].groupby(['URUT','konsentrasi']).count().sort_values(['URUT','konsentrasi'])).reset_index()
	konsentrasi_wide = konsentrasi.pivot(index='URUT', columns='konsentrasi', values='R1006').reset_index()
	#konsentrasi_wide.head()
	print("preprocessing disabilitas konsentrasi done")

	df.loc[df['R610']==1,'school'] = 'h_neverschool'
	df.loc[df['R610']==2,'school'] = 'h_stillschool'
	df.loc[df['R610']==3,'school'] = 'h_notschool'
	df['school'] = pd.Categorical(df['school'], 
	                                 categories=['h_neverschool', 'h_stillschool', 'h_notschool'])
	school = pd.DataFrame(df[['R610', 'school', 'URUT']].groupby(['URUT','school']).count().sort_values(['URUT','school'])).reset_index()
	school_wide = school.pivot(index='URUT', columns='school', values='R610').reset_index()
	#print(rt.head())
	print("preprocessing jumlah RT yang bersekolah done")

	# STATUS KEPEMILIKAN RUMAH
	print("preprocessing household level")
	rt = df.drop_duplicates(subset=['URUT'])
	rt.loc[rt['R1802']==1,'house']= 'h_house1'
	rt.loc[(rt['R1802']==3)|(rt['R1802']==5),'house']= 'h_house2'
	rt.loc[rt['R1802']==2,'house']= 'h_house3'
	rt.loc[rt['R1802']==4,'house']= 'h_house4'
	rt['house'] = pd.Categorical(rt['house'], 
	                               categories=['h_house1','h_house2','h_house3','h_house4'])
	house = pd.DataFrame(rt[['R1802', 'house', 'URUT']].groupby(['URUT','house']).count().sort_values(['URUT','house'])).reset_index()
	house_wide = house.pivot(index='URUT', columns='house', values='R1802').reset_index()
	#print(house_wide.head())
	print("preprocessing kepemilikan rumah done")

	# JENIS LANTAI
	rt.loc[rt['R1808']<=3,'floor']= 'h_floor1'
	rt.loc[(rt['R1808']==4),'floor']= 'h_floor2'
	rt.loc[(rt['R1808']==5) |(rt['R1808']==6),'floor']= 'h_floor3'
	rt.loc[rt['R1808']>=7,'floor']= 'h_floor4'
	rt['floor'] = pd.Categorical(rt['floor'], 
	                               categories=['h_floor1','h_floor2','h_floor3','h_floor4'])
	floor = pd.DataFrame(rt[['R1808', 'floor', 'URUT']].groupby(['URUT','floor']).count().sort_values(['URUT','floor'])).reset_index()
	floor_wide = floor.pivot(index='URUT', columns='floor', values='R1808').reset_index()
	#print(floor_wide.head())
	print("preprocessing jenis lantai done")

	# JENIS DINDING
	rt.loc[rt['R1807']==1,'wall']= 'h_wall1'
	rt.loc[(rt['R1807'].isin([2,3])),'wall']= 'h_wall2'
	rt.loc[rt['R1807'].isin([4,6]),'wall']= 'h_wall3'
	rt.loc[rt['R1807']==7,'wall']= 'h_wall4'
	rt['wall'] = pd.Categorical(rt['wall'], 
	                               categories=['h_wall1','h_wall2','h_wall3','h_wall4'])
	wall = pd.DataFrame(rt[['R1807', 'wall', 'URUT']].groupby(['URUT','wall']).count().sort_values(['URUT','wall'])).reset_index()
	wall_wide = wall.pivot(index='URUT', columns='wall', values='R1807').reset_index()
	#print(wall_wide.head())
	print("preprocessing jenis dinding done")

	# JENIS ATAP
	if year!=2024:
		rt.loc[rt['R1806']==1,'roof']= 'h_roof1'
		rt.loc[(rt['R1806']==2),'roof']= 'h_roof2'
		rt.loc[rt['R1806'].isin([3,4,5,6]),'roof']= 'h_roof3'
		rt.loc[rt['R1806'].isin([7,8]),'roof']= 'h_roof4'
		rt['roof'] = pd.Categorical(rt['roof'], 
		                               categories=['h_roof1','h_roof2','h_roof3','h_roof4'])
		roof = pd.DataFrame(rt[['R1806', 'roof', 'URUT']].groupby(['URUT','roof']).count().sort_values(['URUT','roof'])).reset_index()
		roof_wide = roof.pivot(index='URUT', columns='roof', values='R1806').reset_index()
	else:
		rt.loc[rt['R1806A']==1,'roof']= 'h_roof1'
		rt.loc[(rt['R1806A']==2),'roof']= 'h_roof2'
		rt.loc[rt['R1806A'].isin([3,4,5,6]),'roof']= 'h_roof3'
		rt.loc[rt['R1806A'].isin([7,8]),'roof']= 'h_roof4'
		rt['roof'] = pd.Categorical(rt['roof'], 
		                               categories=['h_roof1','h_roof2','h_roof3','h_roof4'])
		roof = pd.DataFrame(rt[['R1806A', 'roof', 'URUT']].groupby(['URUT','roof']).count().sort_values(['URUT','roof'])).reset_index()
		roof_wide = roof.pivot(index='URUT', columns='roof', values='R1806A').reset_index()
	#print(roof_wide.head())
	print("preprocessing jenis atap done")

	# SUMBER AIR MINUM
	rt.loc[rt['R1810A']==1,'dwater']= 'h_dwater1'
	rt.loc[(rt['R1810A'].isin([2,3])),'dwater']= 'h_dwater2'
	rt.loc[rt['R1810A'].isin([4,5,7]),'dwater']= 'h_dwater3'
	rt.loc[rt['R1810A'].isin([6,8]),'dwater']= 'h_dwater4'
	rt.loc[rt['R1810A']>=9,'dwater']= 'h_dwater5'
	rt['dwater'] = pd.Categorical(rt['dwater'], 
	                               categories=['h_dwater1','h_dwater2','h_dwater3','h_dwater4','h_dwater5'])
	dwater = pd.DataFrame(rt[['R1810A', 'dwater', 'URUT']].groupby(['URUT','dwater']).count().sort_values(['URUT','dwater'])).reset_index()
	dwater_wide = dwater.pivot(index='URUT', columns='dwater', values='R1810A').reset_index()
	#print(dwater_wide.head())
	print("preprocessing sumber air minum done")

	# SUMBER LISTRIK
	rt.loc[rt['R1816']<=2,'lighting']= 'h_lighting1'
	rt.loc[rt['R1816']==3,'lighting']= 'h_lighting2'
	rt.loc[rt['R1816']==4,'lighting']= 'h_lighting3'
	rt['lighting'] = pd.Categorical(rt['lighting'], 
	                               categories=['h_lighting1','h_lighting2','h_lighting3'])
	lighting = pd.DataFrame(rt[['R1816', 'lighting', 'URUT']].groupby(['URUT','lighting']).count().sort_values(['URUT','lighting'])).reset_index()
	lighting_wide = lighting.pivot(index='URUT', columns='lighting', values='R1816').reset_index()
	#print(lighting_wide.head())
	print("preprocessing sumber listrik done")

	# DAYA LISTRIK
	rt.loc[rt['R1816B1']==1,'epower']= 'h_epower1'
	rt.loc[rt['R1816B1']==2,'epower']= 'h_epower2'
	rt.loc[rt['R1816B1']>=3,'epower']= 'h_epower3'
	rt['epower'] = pd.Categorical(rt['epower'], 
	                               categories=['h_epower1','h_epower2','h_epower3'])
	epower = pd.DataFrame(rt[['R1816B1', 'epower', 'URUT']].groupby(['URUT','epower']).count().sort_values(['URUT','epower'])).reset_index()
	epower_wide = epower.pivot(index='URUT', columns='epower', values='R1816B1').reset_index()
	#print(epower_wide.head())
	print("preprocessing daya listrik done")

	# JENIS BAHAN BAKAR
	rt.loc[rt['R1817']==1,'cookingfuel']= 'h_cookingfuel1'
	rt.loc[(rt['R1817']==3),'cookingfuel']= 'h_cookingfuel2'
	rt.loc[rt['R1817'].isin([2,4,6]),'cookingfuel']= 'h_cookingfuel3'
	rt.loc[rt['R1817'].isin([7,8,9,10,11]),'cookingfuel']= 'h_cookingfuel4'
	rt.loc[rt['R1817']==0,'cookingfuel']= 'h_cookingfuel5'
	rt['cookingfuel'] = pd.Categorical(rt['cookingfuel'], 
	                               categories=['h_cookingfuel1','h_cookingfuel2','h_cookingfuel3','h_cookingfuel4','h_cookingfuel5'])
	cookingfuel = pd.DataFrame(rt[['R1817', 'cookingfuel', 'URUT']].groupby(['URUT','cookingfuel']).count().sort_values(['URUT','cookingfuel'])).reset_index()
	cookingfuel_wide = cookingfuel.pivot(index='URUT', columns='cookingfuel', values='R1817').reset_index()
	#print(cookingfuel_wide.head())
	print("preprocessing bahan bakar done")

	rt.loc[(rt['R1809A']==1) & (rt['R1809B']==1),'toiltype'] = 'h_toiltype1'
	rt.loc[(rt['R1809A'].isin([2,3])) & (rt['R1809B']==1),'toiltype'] = 'h_toiltype2'
	rt.loc[(rt['R1809A']==4) & (rt['R1809B']==1),'toiltype'] = 'h_toiltype3'
	rt.loc[(rt['R1809A']==1) & (rt['R1809B']==2),'toiltype'] = 'h_toiltype4'
	rt.loc[(rt['R1809A'].isin([2,3])) & (rt['R1809B']==2),'toiltype'] = 'h_toiltype5'
	rt.loc[(rt['R1809A']==4) & (rt['R1809B']==2),'toiltype'] = 'h_toiltype6'
	rt['toiltype'] = pd.Categorical(rt['toiltype'], 
	                               categories=['h_toiltype1','h_toiltype2','h_toiltype3',
	                                          'h_toiltype4', 'h_toiltype5', 'h_toiltype6'])

	toiltype = pd.DataFrame(rt[['R1809A', 'toiltype', 'URUT']].groupby(['URUT','toiltype']).count().sort_values(['URUT','toiltype'])).reset_index()
	toiltype_wide = toiltype.pivot(index='URUT', columns='toiltype', values='R1809A').reset_index()
	#print(toiltype_wide.head())
	print("preprocessing jenis toilet done")

	rt.loc[(rt['R1809A']==1) & (rt['R1809C']==1),'septic'] = 'h_septic1'
	rt.loc[(rt['R1809A'].isin([2,3])) & (rt['R1809C']==1),'septic'] = 'h_septic2'
	rt.loc[(rt['R1809A']==4) & (rt['R1809C']==1),'septic'] = 'h_septic3'
	rt.loc[(rt['R1809A']==1) & (rt['R1809C']==2),'septic'] = 'h_septic4'
	rt.loc[(rt['R1809A'].isin([2,3])) & (rt['R1809C']==2),'septic'] = 'h_septic5'

	rt['septic'] = pd.Categorical(rt['septic'], 
	                               categories=['h_septic1','h_septic2','h_septic3',
	                                          'h_septic4', 'h_septic5'])

	septic = pd.DataFrame(rt[['R1809C', 'septic', 'URUT']].groupby(['URUT','septic']).count().sort_values(['URUT','septic'])).reset_index()
	septic_wide = septic.pivot(index='URUT', columns='septic', values='R1809C').reset_index()
	#print(septic_wide.head())
	print("preprocessing jenis sanitasi done")

	# ASET
	rt['h_asset_lpg5kg'] = np.where(rt['R2001A']==1, 1, 0)
	rt['h_asset_fridge'] = np.where(rt['R2001B']==1, 1, 0)
	rt['h_asset_ac'] = np.where(rt['R2001C']==1, 1, 0)
	rt['h_asset_wheater'] = np.where(rt['R2001D']==1, 1, 0)
	rt['h_asset_phone'] = np.where(rt['R2001E']==1, 1, 0)
	rt['h_asset_computer'] = np.where(rt['R2001F']==1, 1, 0)
	rt['h_asset_jewelry'] = np.where(rt['R2001G']==1, 1, 0)
	rt['h_asset_motorcycle'] = np.where(rt['R2001H']==1, 1, 0)
	rt['h_asset_boat'] = np.where(rt['R2001I']==1, 1, 0)
	rt['h_asset_motorboat'] = np.where(rt['R2001J']==1, 1, 0)
	rt['h_asset_car'] = np.where(rt['R2001K']==1, 1, 0)
	rt['h_asset_tv'] = np.where(rt['R2001L']==1, 1, 0)
	rt['h_asset_land'] = np.where(rt['R2001M']==1, 1, 0)
	smartphone = df[['URUT', 'R802']].groupby('URUT').mean().reset_index()
	rt['h_asset_smartphone'] = np.where(smartphone['R802']<=1, 1, 0)
	print("preprocessing asset done")

	# PENGGUNAAN INTERNET
	internet = df[['URUT', 'R808']].groupby('URUT').mean().reset_index()
	rt['h_asset_internet'] = np.where(internet['R808']<=1, 1, 0)
	print("preprocessing penggunaan internet done")

	# JUMLAH KELUARGA
	rt['h_nfamily'] = rt['R1801']
	print("preprocessing jumlah keluarga done")

	# TIDAK ADA
	rt['h_luaslantai'] = rt['R1804']
	rt['h_lnluaslantai'] = np.log(rt['R1804'])
	print("preprocessing luas lantai per kapita done")


	all_dfs = [rt, marriage_wide, umur_gender_ijazah, school_wide, epower_wide, sector_wide, melihat_wide, mendengar_wide, berjalan_wide, 
	           menggerakkan_wide, perilaku_wide, komunikasi_wide, mengurus_wide, konsentrasi_wide,
	           house_wide, floor_wide, wall_wide, roof_wide, dwater_wide, lighting_wide, cookingfuel_wide, toiltype_wide, septic_wide,]
	rt_complete = reduce(lambda  left,right: pd.merge(left,right,on=['URUT'],
	                                            how='outer'), all_dfs)

	rt_complete['kode_kab'] = rt_complete['R101'].apply(lambda x: x*100)+rt_complete['R102']
	rt_complete['pcexp'] = rt_complete['KAPITA']
	rt_complete['lpcexp'] = np.log(rt_complete['KAPITA'])
	rt_complete['lfood'] = np.log(rt_complete['FOOD'])
	if year!=2024:
		rt_complete['lnonfood'] = np.log(rt_complete['NONFOOD'])
	else:
		rt_complete['lnonfood'] = np.log(rt_complete['NFOOD'])
	rt_complete['lexpend'] = np.log(rt_complete['EXPEND'])
	for kab in np.unique(rt_complete['kode_kab']):
		seriesPCEXP =  rt_complete.loc[rt_complete['kode_kab']==kab, 'pcexp']
		rank = compute_decile_ranks(torch.tensor(np.array(seriesPCEXP)))
		rt_complete.loc[(rt_complete['kode_kab']==kab) , 'decile'] = rank
	rt_complete['decile'] = rt_complete['decile'].astype('int')
	print("merging household and individuals done")

	rt_complete.to_csv(path+'/susenas_clean_'+str(year)+'.csv', index=False)
	print("clean susenas data has been saved in the directory")

