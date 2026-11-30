# Project-Starlight — v1.1.0

طبقه‌بندی اجرام آسمانی SDSS17 با Principal Component Analysis (PCA) و Gaussian Naive Bayes (GNB).

## اجرای مستقیم در Jupyter Notebook (روش پیشنهادی)

سه Notebook آماده اجرا در ریشه مخزن قرار دارند. نیازی به ساخت دستی سلول‌ها یا کپی کد نیست.

| Notebook | بلوک‌ها | سلول کد |
|---|---|---:|
| [01_Custom_PCA.ipynb](01_Custom_PCA.ipynb) | B00–B07: ورودی، استانداردسازی، کوواریانس، Jacobi، PCA، بازسازی و MSRE | 14 |
| [02_Gaussian_Naive_Bayes.ipynb](02_Gaussian_Naive_Bayes.ipynb) | B08–B10: آموزش GNB، امتیاز هر کلاس، پیش‌بینی و خروجی داوری؛ آماده‌سازی نمونه مستقل | 7 |
| [03_SDSS17_Analysis.ipynb](03_SDSS17_Analysis.ipynb) | A00–A07: داده واقعی، پاک‌سازی، تقسیم گروهی، PCA، ارزیابی، شش نمودار و خروجی | 21 |

1. مخزن را clone کنید یا ZIP آن را استخراج کنید. فایل اصلی `archive.zip` را بدون استخراج در ریشه پروژه بگذارید (تنها Notebook سوم به آن نیاز دارد).
2. محیط Conda اختصاصی با Python 3.13 و کتابخانه‌های مشخص در [requirements-notebook.txt](requirements-notebook.txt) را آماده کنید. اگر قبلاً نصب کرده‌اید، نصب دوباره لازم نیست.
3. در ترمینال فعال همان محیط، از ریشه پروژه `jupyter notebook` را اجرا کنید. فایل‌های بالا را باز کنید؛ برای اجرای مرحله‌ای Shift+Enter و برای اجرای یکجا Run All را انتخاب کنید. کرنل باید از محیط starlight باشد.
4. هر Notebook در کرنل تازه مستقل از دو Notebook دیگر اجرا می‌شود. سلول‌های داخل هر فایل به ترتیب به یکدیگر وابسته‌اند. تغییر کد آموزشی خودکار به فایل مستقل داوری منتقل نمی‌شود.
5. Notebook سوم خروجی‌های تازه را در `notebook_outputs/results/` و `notebook_outputs/figures/` می‌نویسد، نه خروجی‌های ثبت‌شده در مخزن. مقایسه با اعداد مرجع به‌صورت خودکار در آخرین سلول انجام می‌شود.

برای نصب محیط Notebook (فقط در صورت نبود وابستگی‌ها):

```cmd
conda activate starlight
python -m pip install -r requirements-notebook.txt
jupyter notebook
```

فایل `analysis/run_analysis.py` برای اجرای خط فرمان باقی می‌ماند، اما برای اجرای سلول‌به‌سلول آن را در ویرایشگر Jupyter باز نکنید. [شواهد آزمون Notebookها](docs/NOTEBOOK-VALIDATION.md).

## ساختار پروژه

| مسیر | مسئولیت |
|---|---|
| [docs/PROJECT-SPEC.md](docs/PROJECT-SPEC.md) | مشخصات پروژه و معیارهای پذیرش |
| [submission/starter_code.py](submission/starter_code.py) | برنامه مستقل داوری I/O با ده بلوک B01–B10؛ تنها کتابخانه استاندارد پایتون |
| [tests/](tests/) | 31 آزمون واحد، عددی، حالت مرزی و ورودی/خروجی |
| [analysis/run_analysis.py](analysis/run_analysis.py) | پاک‌سازی، تقسیم گروهی، تحلیل PCA، GNB، مقایسه مرجع و تولید نمودار |
| [data/README.md](data/README.md) | منبع و آماده‌سازی داده خام |
| [results/analysis.json](results/analysis.json) | تمام نتایج ماشین‌خوان، از جمله ماتریس‌های درهم‌ریختگی |
| [results/metrics.csv](results/metrics.csv) و [results/loadings.csv](results/loadings.csv) | معیارهای ارزیابی و بارگذاری‌ها |
| [figures/](figures/) | شش شکل تحلیل |
| [report/report.pdf](report/report.pdf) | گزارش فنی فارسی، 8 صفحه |
| [report/report.html](report/report.html) | منبع قابل ویرایش گزارش |

## اجرا و آزمون

Python 3.13.5 محیط آزموده‌شده است. برنامه داوری مستقل است و به نصب وابستگی نیاز ندارد. از ریشه مخزن:

```bash
python -m unittest discover -s tests -v
python submission/starter_code.py < input.txt
```

برنامه داوری با نمونه صورت‌مسئله و 31 آزمون محلی بررسی شده است؛ هنوز در سامانه Quera ارسال یا داوری نشده است.

## بازتولید تحلیل

فایل `archive.zip` ارسالی (حاوی `star_classification.csv`) را در پوشه ریشه قرار دهید یا مسیر CSV را به `--data` بدهید. داده خام و فایل صورت‌مسئله در مخزن عمومی ثبت نشده‌اند. راهنمای داده را ببینید. SHA-256 فایل CSV: `faefcad9b950309282024dd351289ee14ae30f65a7b2ef32c9fa442da9dbe585`.

```bash
python -m venv .venv
# activate environment according to your operating system
python -m pip install -r requirements.txt
python analysis/run_analysis.py --data archive.zip
python -m weasyprint report/report.html report/report.pdf
```

برای بازسازی PDF، WeasyPrint و کتابخانه‌های سیستمی آن و فونت Noto Sans Arabic و DejaVu Sans لازم‌اند. گزارش HTML حاوی متن تفسیری و اعداد ثبت‌شده همین اجرای مشخص است؛ در صورت تغییر آزمایش، متن و جدول‌ها نیز باید بازبینی شوند. اجرای تحلیل نتایج و شکل‌ها را بازتولید می‌کند.

## نتایج آزمایش ثبت‌شده

داده پاک: 99,999 رکورد؛ آموزش: 79,999؛ آزمون: 20,000؛ همپوشانی گروه obj_ID: صفر؛ بذر: 42. تمام هشت مقدار k از یک تقسیم ثابت استفاده می‌کنند.

| مدل / معیار | نتیجه |
|---|---:|
| Scree elbow | k=2؛ 70.51% واریانس |
| حفظ حداقل 95% واریانس | k=5؛ 98.38% واریانس |
| بهترین مشاهده در میان PCA با prior تجربی | k=6؛ Accuracy 83.37%؛ Macro-F1 80.09% |
| GNB بدون PCA | Accuracy 91.98%؛ Macro-F1 91.13% |

بهترین k از نظر عملکرد آزمون یک نتیجه توصیفی است، نه انتخاب مدل با اعتبارسنجی مستقل. برای انتخاب مدل استقرار، اعتبارسنجی گروهی روی آموزش و آزمون نهایی دست‌نخورده لازم است. توضیح تصمیم‌های مرزی، محدودیت‌ها و منابع در گزارش آمده است.

## مجوز

[LICENSE](LICENSE)
